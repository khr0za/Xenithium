#!/usr/bin/env python3
"""Plays agent sessions like real ones against an OpenAI-compatible server and measures every turn. Needs Pillow.

  agent_sessions.py --port 8000 --sessions 8                4 runners and 4 coders, one of the coders to 200,000 tokens
  agent_sessions.py --port 8000 --sessions 1 --kinds coder  one coder
  agent_sessions.py --show 3 --sessions 2                   prints the first 3 turns of each session, sends nothing

A session has a fixed system text with tools, 20 to 40 turns and a pause for the tool between two turns (0.5 to 20 s). Its context
grows from about 10,000 to about 100,000 tokens. Every turn sends the whole chat again, with the model's own answers in it.
  runner   every turn brings a new screenshot (1280x800, JPEG) and the page's text; the answer describes the page and clicks a button
  coder    every turn brings a tool result (source code, 200 to 5,000 tokens); the answer is a tool call with a note or an edit
  user     no agent: every turn is a new chat with one short question (--kinds user,runner,coder,runner,coder,runner,coder,coder)
The long session (the last coder, from 4 sessions on) starts a minute later with a prompt of 60,000 tokens and grows to 200,000.
Everything that is sent follows from --seed, except the model's own answers.

Every part and every page has its own code word, and the right answer holds it: `bad` counts the answers without it, with a code word
of another session, or with a click beside the button. Columns of a turn:
  new      prompt tokens that the server read; again: those of them that it had seen in the session's turn before
  ttft     s from the request to the first token; tok/s: speed after the first token
  stop     the longest pause inside the answer's text, ms (a tool call does not count: the server sends it in one piece at its end)
"""
import argparse
import base64
import glob
import http.client
import io
import json
import math
import multiprocessing
import os
import random
import re
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYLLABLES = "ba ke li mo nu ra se ti vo zu fa ge hi jo pu qua xe yo dri slo".split()
STRING = {"type": "string"}


def tool(name, description, /, **properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)}}}


CODER_TOOLS = [
    tool("read_next", "Stores your review note about the part that you read last, then returns the next part.", code_word=STRING, note=STRING),
    tool("edit_file", "Replaces lines of a file by new text, then returns the next part.", path=STRING, code_word=STRING, new_text=STRING),
    tool("grep", "Searches the project for a regular expression.", pattern=STRING, path=STRING),
    tool("run_command", "Runs a shell command in the project's folder and returns its output.", command=STRING, timeout_s={"type": "integer"}),
    tool("ask_user", "Asks the user a question. Use it only when the work cannot go on.", question=STRING)]
RUNNER_TOOLS = [
    tool("click", "Clicks at a point of the screenshot.", description=STRING, x={"type": "integer", "description": "0 (left) to 1000 (right)"},
         y={"type": "integer", "description": "0 (top) to 1000 (bottom)"}),
    tool("type_text", "Types text into the focused field.", text=STRING),
    tool("press_key", "Presses a key or a combination, for example Enter or ctrl+a.", key=STRING),
    tool("scroll", "Scrolls the page.", direction={"type": "string", "enum": ["up", "down"]}, amount={"type": "integer"}),
    tool("done", "Ends the task with its result.", result=STRING)]


# ---------------------------------------------------------------- what a session sends

def call(name, content="", **arguments):
    return {"role": "assistant", "content": content, "tool_calls": [{"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


# One right turn (two for a coder) before the first real one: the model keeps the form of its first answers.
EXAMPLE = {
    "runner": [
        {"role": "user", "content": "Step 0. Text of the page:\nWelcome. Signed in as admin.\nWrite about 20 words about the page, then call the tool click with the point of the button start."},
        call("click", "The page is the start page of the back office. It greets the admin user and shows one large button with the label start in the middle.",
             description="the button start", x=500, y=512),
        {"role": "tool", "tool_call_id": "call-click", "content": "Done."}],
    "coder": [
        {"role": "user", "content": "Part 0, an example.\n```cpp\nint half(int x) { return x / 2; }\n```\nCall read_next with the code word example and a note of about 20 words about errors and weak places in this part. Quote its names."},
        call("read_next", code_word="example", note="half(int x) rounds towards zero, so half(-3) gives -1 and not -2. The name hides this, and no comment tells the caller about negative values of x."),
        {"role": "tool", "tool_call_id": "call-read_next", "content": "Part 0, a second example.\n```cpp\nint twice(int x) { return x * 2; }\n```\nCall edit_file with the code word second and new_text: the first complete function or declaration of this part, about 4 lines, with better names and comments."},
        call("edit_file", path="example.cpp", code_word="second", new_text="// Twice the value. The caller keeps `value` below INT_MAX / 2.\nint doubled(int value) {\n  return value * 2;\n}"),
        {"role": "tool", "tool_call_id": "call-edit_file", "content": "The example ends here."}]}


def read_all(folder, pattern, longest_line=180):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, pattern), recursive=True)):
        if os.path.getsize(path) < 400000:
            lines = open(path, errors="replace").read().splitlines(True)
            out.append(f"// file: {os.path.relpath(path, folder)}\n" + "".join(l for l in lines if len(l) <= longest_line))
    return "".join(out)


def words(seed, n):
    rng, found = random.Random(f"words {seed}"), set()
    while len(found) < n:
        found.add("".join(rng.choice(SYLLABLES) for _ in range(4)))
    found = sorted(found)
    rng.shuffle(found)
    return found


def screenshot(rng, word, others, text):
    """A page of a back office: a table, a side list, and buttons in random cells. Returns the JPEG and the box of the button `word`."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1280, 800), (246, 247, 250))
    draw, font, big = ImageDraw.Draw(image), ImageFont.load_default(15), ImageFont.load_default(22)
    draw.rectangle((0, 0, 1280, 52), fill=tuple(rng.randrange(20, 90) for _ in range(3)))
    draw.text((20, 14), "Back office - " + rng.choice(["Orders", "Files", "Reports", "Customers", "Invoices"]), fill="white", font=big)
    for i, line in enumerate(text.splitlines()[:26]):
        draw.text((20, 70 + 27 * i), line.strip()[:74], fill=(40, 44, 52), font=font)
    cells = [(x, y) for x in (650, 860, 1070) for y in range(80, 740, 66)]
    rng.shuffle(cells)
    box = None
    for (x, y), label in zip(cells, [word] + others):
        b = (x, y, x + 180, y + 42)
        draw.rounded_rectangle(b, 8, fill=tuple(rng.randrange(150, 235) for _ in range(3)), outline=(90, 90, 100))
        draw.text((x + 14, y + 12), label, fill=(15, 15, 20), font=font)
        box = box or b
    data = io.BytesIO()
    image.save(data, "JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode(), box


class Session:
    """The plan of one session: sizes, pauses, texts and pictures of all its turns."""

    def __init__(self, a, index, kind, source, docs, code_words):
        self.index, self.kind, self.a = index, kind, a
        rng = self.rng = random.Random(f"{a.seed} {index} {kind}")
        self.long = index == a.sessions - 1 and a.sessions >= 4 and not a.no_long
        self.turns = a.turns or (40 if self.long else 50 if kind == "user" else rng.randint(20, 40))
        self.start = 60.0 if self.long else rng.uniform(0, 6)
        self.pauses = [math.exp(rng.uniform(math.log(0.5), math.log(20))) for _ in range(self.turns)]
        if kind == "user":
            self.system, self.tools, self.words = "You are a helpful assistant.", None, []
            sums = [(rng.randrange(100, 900), rng.randrange(100, 900)) for _ in range(self.turns)]
            self.parts = [(f"I have {x} boxes and I buy {y} more. How many boxes do I have then? Give the number, then say in about 40 words how you add two such numbers.", str(x + y)) for x, y in sums]
            return
        first, last = (60000, 200000) if self.long else (a.first, a.context)
        per_picture = 1100 if kind == "runner" else 0
        sizes = [math.exp(rng.uniform(math.log(200), math.log(5000))) for _ in range(self.turns - 1)]
        room = last - first - self.turns * (per_picture + 200)  # 200: an answer
        for _ in range(8):  # to the wanted sum, with 200 and 5,000 as the limits
            f = room / sum(sizes)
            sizes = [min(5000.0, max(200.0, s * f)) for s in sizes]
        system_chars = 6000 if kind == "runner" else 32000
        tools = RUNNER_TOOLS if kind == "runner" else CODER_TOOLS
        self.system = (f"Run {a.salt}. " + (
            "You control a web browser for the user. Each message brings a screenshot (1280x800) and the text of the page. First write what the page shows, "
            "in the asked length, then call the tool click. Its x and y go from 0 to 1000, relative to the width and the height of the screenshot.\n\nHandbook of the back office:\n"
            if kind == "runner" else
            "You are a coding agent. You review a project part by part. Each part ends with an instruction: do exactly that, with one call of the tool that it "
            "names and without other text. The parts come by themselves, in order. Every note is new and is about the newest part only.\n\nRules and documents of the project:\n"))
        self.system += docs[:max(0, system_chars - len(self.system) - len(json.dumps(tools)))]
        self.tools = tools
        sizes = [max(500.0, first - len(self.system + json.dumps(tools)) / a.chars)] + sizes
        at = index * 1500000 % len(source)
        source = source[at:] + source[:at]
        self.words = code_words[index * 1000:][:self.turns]
        self.parts, at = [], 0
        for i, tokens in enumerate(sizes):
            end = source.find("\n", at + int(tokens * a.chars)) + 1
            self.parts.append(self.part(i, source[at:end], code_words[index * 1000 + 100 + 20 * i:][:20]))
            at = end

    def part(self, i, text, others):
        """(message content, box of the right button) of turn i"""
        rng, word = self.rng, self.words[i]
        length = int(math.exp(rng.uniform(math.log(15), math.log(60 if self.kind == "runner" else 300))))
        if self.kind == "runner":
            url, box = screenshot(rng, word, others, text)
            return [{"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": f"Step {i + 1}. Text of the page:\n{text}\nWrite about {length} words about the page, then call the tool click with the point of the button {word}."}], box
        ask = (f"Call edit_file with the code word {word} and new_text: the first complete function or declaration of this part, about {length // 6 + 3} lines, with better names and comments."
               if rng.random() < 0.35 else f"Call read_next with the code word {word} and a note of about {length} words about errors and weak places in this part. Quote its names.")
        return f"Part {i + 1} of {self.turns}.\n```cpp\n{text}```\n{ask}", None

    def messages(self, answers):
        """The chat before answer number len(answers)."""
        if self.kind == "user":
            return [{"role": "system", "content": self.system}, {"role": "user", "content": self.parts[len(answers)][0]}]
        out, now = [{"role": "system", "content": self.system}, *EXAMPLE[self.kind]], len(answers)
        for i in range(now + 1):
            content = self.parts[i][0]
            if self.a.keep and i <= now - self.a.keep:  # old pictures and results leave the chat
                content = [{"type": "text", "text": "[old screenshot removed]"}, content[1]] if self.kind == "runner" else f"Part {i + 1} of {self.turns}. [old result removed]"
            calls = answers[i - 1].get("tool_calls") if i else None
            if calls and self.kind == "coder":
                out += [{"role": "tool", "tool_call_id": c["id"], "content": content if n == 0 else "Only one call at a time."} for n, c in enumerate(calls)]
            else:
                out += [{"role": "tool", "tool_call_id": c["id"], "content": "Done."} for c in calls or []]
                out.append({"role": "user", "content": content})
            if i < now:
                out.append(answers[i])
        return out

    def right(self, i, message):
        if self.kind == "user":
            return self.parts[i][1] in message["content"].replace(",", "")
        if self.kind == "coder":
            return self.words[i] in json.dumps(message).lower()
        try:
            f = json.loads(message["tool_calls"][0]["function"]["arguments"])
            x, y, b = f["x"] * 1.28, f["y"] * 0.8, self.parts[i][1]
            return b[0] - 4 <= x <= b[2] + 4 and b[1] - 4 <= y <= b[3] + 4
        except (KeyError, IndexError, TypeError, ValueError):
            return False


# ---------------------------------------------------------------- one turn

def ask(a, body):
    data = json.dumps(body).encode()
    connection = http.client.HTTPConnection(a.host, a.port, timeout=1200)
    message, calls, stamps, usage, timings, finish = {"role": "assistant", "content": ""}, {}, [], {}, {}, None
    start = time.time()
    connection.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"{response.status}: {response.read().decode(errors='replace')[:400]}")
    for line in response:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        chunk = json.loads(line[5:])
        if chunk.get("error"):
            raise RuntimeError(json.dumps(chunk["error"])[:400])
        usage, timings = chunk.get("usage") or usage, chunk.get("timings") or timings
        for choice in chunk.get("choices") or []:
            delta, finish = choice.get("delta") or {}, choice.get("finish_reason") or finish
            for key in ("content", "reasoning_content"):
                if delta.get(key):
                    message[key] = message.get(key, "") + delta[key]
                    stamps.append(time.time())
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.get("id") or call["id"]
                for key in ("name", "arguments"):
                    call["function"][key] += (part.get("function") or {}).get(key) or ""
    connection.close()
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    seconds, n = time.time() - start, usage.get("completion_tokens", 0)
    # the server sends a tool call in one piece at its end, so the client's clock does not see the first token of such an answer
    decode, speed = (timings["predicted_ms"] / 1000, timings["predicted_per_second"]) if timings else (seconds - stamps[0] + start, (n - 1) / max(1e-3, seconds - stamps[0] + start))
    return message, {"ttft": seconds - decode, "seconds": seconds, "out": n, "tok_s": speed, "stop_ms": 1000 * max([b - c for b, c in zip(stamps[1:], stamps)], default=0),
                     "prompt": usage.get("prompt_tokens", 0), "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                     "source": (usage.get("prompt_tokens_details") or {}).get("cache_source"), "finish": finish, "timings": timings, "bytes": len(data)}


def play(a, session, model, t0, queue):
    answers, before = [], 0
    time.sleep(max(0, t0 + session.start - time.time()))
    for i in range(session.turns):
        if a.minutes and time.time() - t0 > 60 * a.minutes:
            break
        body = {"model": model, "messages": session.messages(answers), **({"tools": session.tools} if session.tools else {}), "max_tokens": a.max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, **a.extra}
        r = {"session": session.index, "kind": session.kind + (" long" if session.long else ""), "turn": i + 1, "t": round(time.time() - t0, 2)}
        try:
            message, m = ask(a, body)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as e:
            queue.put({**r, "error": f"{type(e).__name__}: {e}"})
            break
        new = m["prompt"] - m["cached"]
        r.update(m, new=new, again=max(0, before - m["cached"]), right=session.right(i, message), answer=message)
        before = m["prompt"] + m["out"] if session.tools else 0
        queue.put(r)
        answers.append(message)
        if i + 1 < session.turns:
            time.sleep(session.pauses[i])
    queue.put(None)


# ---------------------------------------------------------------- the report

def quantile(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def metrics(a):
    out = {}
    with urllib.request.urlopen(f"http://{a.host}:{a.port}/metrics", timeout=20) as f:
        for line in f.read().decode().splitlines():
            if line and line[0] != "#" and "_bucket" not in line:
                name, value = line.rsplit(" ", 1)
                out[name] = float(value)
    return out


def table(rows, wall):
    head = ["", "turns", "ttft median", "ttft p95", "ttft max", "tok/s median", "tok/s p5", "stop p95 ms", "stop max ms", "read new", "read again", "from cache", "out", "bad"]
    lines = [head]
    kinds = sorted({r["kind"] for r in rows})
    for name, g in [(k, [r for r in rows if r["kind"] == k]) for k in kinds] + ([("all", rows)] if len(kinds) > 1 else []):
        speed = [r["tok_s"] for r in g if r["out"] >= 20]
        lines.append([name, len(g)] + [f"{quantile([r['ttft'] for r in g], q):.2f}" for q in (0.5, 0.95, 1)] + [f"{quantile(speed, q):.0f}" for q in (0.5, 0.05)]
                     + [f"{quantile([r['stop_ms'] for r in g if r['stop_ms']], q):.0f}" for q in (0.95, 1)] + [sum(r["new"] for r in g), sum(r["again"] for r in g)]
                     + [f"{100 * sum(r['cached'] for r in g) / max(1, sum(r['prompt'] for r in g)):.1f}%", sum(r["out"] for r in g), sum(not r["right"] or r["mixed"] for r in g)])
    print("\n" + "\n".join("| " + " | ".join(map(str, l)) + " |" for l in [lines[0], ["---"] * len(head)] + lines[1:]))
    print(f"\nTotal {wall:.0f} s, {len({r['session'] for r in rows})} sessions, largest context {max(r['prompt'] + r['out'] for r in rows)} tokens, "
          f"sum of the last contexts {sum(max(r['prompt'] + r['out'] for r in rows if r['session'] == s) for s in {r['session'] for r in rows})} tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--kinds", default="runner,coder", help="given to the sessions in turn")
    p.add_argument("--turns", type=int, default=0, help="turns of every session (0: 20 to 40)")
    p.add_argument("--context", type=int, default=100000, help="tokens at the end of a session")
    p.add_argument("--first", type=int, default=10000, help="tokens of a session's first prompt")
    p.add_argument("--no-long", action="store_true", help="no session to 200,000 tokens")
    p.add_argument("--keep", type=int, default=0, help="only the newest N pictures and tool results stay in the chat (0: all)")
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--extra", type=json.loads, default={"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, help="JSON, more fields of every request")
    p.add_argument("--chars", type=float, default=3.1, help="characters for each token of the source text")
    p.add_argument("--text", default=REPO, help="folder with src/ and docs/ for the texts; the same folder for two runs that are compared")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--salt", default=str(int(time.time())), help="a word in the system text, so that no run finds the cache of an earlier one (one other word can change the model's answers)")
    p.add_argument("--minutes", type=float, default=0, help="no new turn after this time")
    p.add_argument("--out", help="JSON lines, one for each turn, then one with the server's counters")
    p.add_argument("--show", type=int, help="print the first N turns of each session and send nothing")
    a = p.parse_args()

    source, docs = read_all(a.text, "src/**/*.[ch]pp"), read_all(a.text, "docs/*.md", 2000)
    code_words, kinds = words(a.seed, 1000 * a.sessions), a.kinds.split(",")
    sessions = [Session(a, i, kinds[i % len(kinds)], source, docs, code_words) for i in range(a.sessions)]
    if a.show:
        for s in sessions:
            print(f"######## session {s.index} {s.kind}: {s.turns} turns, starts at {s.start:.0f} s, pauses {[round(x, 1) for x in s.pauses]}")
            print("SYSTEM", s.system[:700], f"... ({len(s.system)} characters, tools {len(json.dumps(s.tools))})")
            for i in range(a.show):
                text = s.parts[i][0] if s.kind != "runner" else s.parts[i][0][1]["text"] + f"  [picture, button at {s.parts[i][1]}]"
                print(f"---- turn {i + 1}, {len(text)} characters\n{text[:500]}\n ...\n{text[-400:]}")
        return
    with urllib.request.urlopen(f"http://{a.host}:{a.port}/v1/models", timeout=20) as f:
        model = json.load(f)["data"][0]["id"]
    queue, before, t0 = multiprocessing.Queue(), metrics(a), time.time() + 1
    for s in sessions:
        multiprocessing.Process(target=play, args=(a, s, model, t0, queue), daemon=True).start()
    print(f"{'time':>6} {'session':>14} turn {'prompt':>7} {'new':>6} {'again':>6} {'ttft':>6} {'out':>4} {'tok/s':>6} {'stop':>5}")
    owner, rows, errors, running = {w: i // 1000 for i, w in enumerate(code_words)}, [], 0, a.sessions
    out = open(a.out or os.devnull, "w", buffering=1)
    while running:
        r = queue.get()
        if r is None:
            running -= 1
        elif "error" in r:
            errors += 1
            running -= 1
            print(f"{r['t']:6.1f} {r['session']:>2} {r['kind']:>11} {r['turn']:>4} ERROR {r['error']}", flush=True)
        else:
            r["mixed"] = any(owner.get(w, r["session"]) != r["session"] for w in re.findall(r"[a-z]+", json.dumps(r["answer"]).lower()))
            rows.append(r)
            out.write(json.dumps(r) + "\n")
            print(f"{r['t']:6.1f} {r['session']:>2} {r['kind']:>11} {r['turn']:>4} {r['prompt']:>7} {r['new']:>6} {r['again']:>6} {r['ttft']:6.2f} {r['out']:>4} {r['tok_s']:6.0f} "
                  f"{r['stop_ms']:5.0f}{'' if r['right'] else ' WRONG'}{' MIXED' if r['mixed'] else ''}{'' if r['finish'] in ('stop', 'tool_calls') else ' ' + str(r['finish'])}{'' if r['source'] in ('cards', None) else ' from ' + r['source']}", flush=True)
    wall, after = time.time() - t0, metrics(a)
    out.write(json.dumps({"counters": {k: round(v - before.get(k, 0), 4) for k, v in after.items() if v != before.get(k, 0)}, "wall": wall, "args": vars(a)}) + "\n")
    if rows:
        table(rows, wall)
    print(f"errors {errors}")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
