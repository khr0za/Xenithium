#!/usr/bin/env python3
"""Agent loop with screenshots against an OpenAI-compatible server (Python standard library only).

  loop.py --base-url URL/v1 --model NAME --playwright DIR    the back office task: 40 right steps, then done(result)
  loop.py --base-url URL/v1 --model NAME --cases --images DIR    single requests that check the API
  loop.py --mock --playwright DIR [--mock-faults]    the loop against a built-in server that plays the perfect agent
  loop.py --mock --cases --images DIR                the API cases against the same built-in server

Every request sends the whole history again, with all the old screenshots. One JSON line per request goes to --out.
"""
import argparse
import base64
import concurrent.futures
import http.client
import http.server
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- one request

class Server:
    def __init__(self, base_url, model, api_key="", timeout=900, extra=None):
        self.base_url, self.model, self.api_key, self.timeout, self.extra = base_url.rstrip("/"), model, api_key, timeout, extra or {}

    def body(self, messages, **more):
        return {"model": self.model, "messages": messages, **more, **self.extra}

    def running(self):
        """Sum of the *requests_running* gauges of GET /metrics, None when there is none."""
        root = re.sub(r"/v1$", "", self.base_url)
        request = urllib.request.Request(root + "/metrics", headers={"Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(request, timeout=20) as f:
            found = re.findall(r"^[\w:]*requests_running[\w:]*(?:\{.*\})?\s+([\d.eE+-]+)", f.read().decode(), re.M)
        return sum(map(float, found)) if found else None


def chat(server, body, stream=False, close_after=None):
    """One chat completion. A stream is assembled to the same message that a plain answer has.
    close_after=N closes the connection after N chunks."""
    if stream:
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    data = json.dumps(body).encode()
    r = {"status": 0, "seconds": 0, "ttft": None, "message": None, "finish_reason": None, "usage": {}, "timings": None,
         "error": None, "stream_problems": [], "bytes": len(data)}
    url = urllib.parse.urlsplit(server.base_url)
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = kind(url.hostname, url.port, timeout=server.timeout)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {server.api_key}"}
    start = time.time()
    response = None
    try:
        try:
            connection.request("POST", url.path + "/chat/completions", data, headers)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the server may answer before it has read a large body
        response = connection.getresponse()
        r["status"] = response.status
        if response.status != 200:
            r["error"] = response.read().decode(errors="replace")[:600]
        elif stream:
            read_stream(response, r, start, close_after)
        else:
            answer = json.loads(response.read())
            choice = answer["choices"][0]
            r.update(message=choice["message"], finish_reason=choice.get("finish_reason"), usage=answer.get("usage") or {}, timings=answer.get("timings"))
    except (OSError, http.client.HTTPException, ValueError, LookupError) as e:
        r["error"] = f"{type(e).__name__}: {e}"
    finally:
        if response:
            response.close()
        connection.close()
    r["seconds"] = round(time.time() - start, 3)
    return r


def read_stream(response, r, start, close_after):
    text, calls, chunks, done = {}, {}, 0, False
    for line in response:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if done:
            r["stream_problems"].append("data after [DONE]")
        if payload == "[DONE]":
            done = True
            continue
        chunk = json.loads(payload)
        if chunk.get("error"):
            r["error"] = json.dumps(chunk["error"])[:600]
        r["usage"] = chunk.get("usage") or r["usage"]
        r["timings"] = chunk.get("timings") or r["timings"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            r["finish_reason"] = choice.get("finish_reason") or r["finish_reason"]
            for key in ("content", "reasoning_content", "reasoning"):
                if delta.get(key):
                    text[key] = text.get(key, "") + delta[key]
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.get("id") or call["id"]
                function = part.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
            if r["ttft"] is None and (text or calls):
                r["ttft"] = round(time.time() - start, 3)
        chunks += 1
        if close_after and chunks >= close_after:
            return
    r["message"] = {"role": "assistant", "content": text.pop("content", None), **text}
    if calls:
        r["message"]["tool_calls"] = [calls[i] for i in sorted(calls)]
    problems = r["stream_problems"]
    if not done:
        problems.append("no [DONE]")
    if not r["usage"]:
        problems.append("no usage chunk")
    if not r["finish_reason"]:
        problems.append("no finish_reason")
    for call in calls.values():
        if not call["id"]:
            problems.append("a tool call without an id")
        try:
            json.loads(call["function"]["arguments"])
        except ValueError:
            problems.append("arguments are not JSON: " + call["function"]["arguments"][:200])


# ---------------------------------------------------------------- tools, images, coordinates

def tool(name, description, **parameters):
    """parameters: name=(type, description)"""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in parameters.items()},
        "required": list(parameters), "additionalProperties": False}}}


def click_tool(coord_hint=None, point=False):
    """point: one argument `coordinate` [x, y], the form that Qwen models write by themselves"""
    form = f", as {coord_hint}" if coord_hint else ""
    if point:
        t = tool("click", "Click a position on the screenshot.", coordinate=("array", "[x, y] of the position to click" + form))
        t["function"]["parameters"]["properties"]["coordinate"].update(items={"type": "number"}, minItems=2, maxItems=2)
        return t
    return tool("click", f"Click a position on the screenshot. x, y: position to click{form}.",
                x=("number", "position from the left" + form), y=("number", "position from the top" + form))


def loop_tools(coord_hint, point=False):
    return [click_tool(coord_hint, point),
            tool("type_text", "Type text into the field that has the focus. Click the field first.", text=("string", "the text")),
            tool("scroll", "Scroll the page.", dy=("number", "distance in pixels, a positive number scrolls down")),
            tool("read_page", "Return the text of the page."),
            tool("done", "Finish the task.", result=("string", "the result code that the page shows"))]


def check_call(call, tools):
    """(name, arguments, problem) of one tool call; problem is None when the arguments fit the schema."""
    name, raw = call["function"]["name"], call["function"]["arguments"]
    schema = next((t["function"]["parameters"] for t in tools if t["function"]["name"] == name), None)
    if schema is None:
        return name, None, f"there is no tool {name!r}"
    try:
        arguments = json.loads(raw or "{}")
    except ValueError as e:
        return name, None, f"arguments are not valid JSON: {e}"
    if not isinstance(arguments, dict):
        return name, None, "arguments are not an object"
    for key in schema["required"]:
        if key not in arguments:
            return name, arguments, f"argument {key!r} is missing"
    for key, value in arguments.items():
        want = schema["properties"].get(key, {}).get("type")
        if want is None:
            return name, arguments, f"unknown argument {key!r}"
        number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        good = isinstance(value, str) if want == "string" else isinstance(value, list) and len(value) == 2 and all(map(number, value)) if want == "array" else number(value)
        if not good:
            return name, arguments, f"argument {key!r} is not a {want}"
    return name, arguments, None


def image_part(data, kind="png"):
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + (data if isinstance(data, str) else base64.b64encode(data).decode())}}


def text_part(text):
    return {"type": "text", "text": text}


def scaled_size(width, height, factor, max_pixels):
    """The image size that a Qwen-type server works with (smart_resize)."""
    w, h = max(factor, round(width / factor) * factor), max(factor, round(height / factor) * factor)
    if w * h > max_pixels:
        shrink = math.sqrt(width * height / max_pixels)
        w, h = (max(factor, math.floor(v / shrink / factor) * factor) for v in (width, height))
    return w, h


def image_count(messages):
    return sum(part["type"] == "image_url" for m in messages if isinstance(m["content"], list) for part in m["content"])


def wh(text):
    return tuple(int(v) for v in text.split("x"))


def repeated_piece(text):
    """A piece of 40 characters that is 4 times or more in the text, or None."""
    seen = {}
    for i in range(len(text) - 39):
        piece = text[i:i + 40]
        seen[piece] = seen.get(piece, 0) + 1
        if seen[piece] >= 4 and text.count(piece) >= 4:
            return piece
    return None


# ---------------------------------------------------------------- the loop

class Browser:
    """The node process that shows the page. One process serves all the loops."""
    def __init__(self, args):
        self.lock = threading.Lock()
        self.process = subprocess.Popen(["node", os.path.join(HERE, "browser.mjs"), "drive", "--playwright", args.playwright, "--chrome", args.chrome, "--jpeg", str(args.jpeg)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def do(self, page, op, **more):
        with self.lock:
            self.process.stdin.write(json.dumps({"page": page, "op": op, **more}) + "\n")
            self.process.stdin.flush()
            answer = json.loads(self.process.stdout.readline())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def close(self):
        self.process.stdin.close()
        self.process.wait()


SYSTEM = ("You operate a web page with tools. You see the page only on screenshots. Call one tool in each answer. "
          "After each call you get a new screenshot. The page changes its layout after each step, so look at the newest screenshot.")
TASK = ("Shift {seed}. Do all the records of this shift in the Lantern back office. The panel \"Work order\" on the page tells you each step and the order. "
        "Do only these steps, one after the other. When the page shows \"Shift closed\", call done with the result code that the page shows. This is the page now.")
NUDGE = "You did not call a tool. Continue the task: call one tool now."
LIVE = {}  # seed -> newest page state; only the mock reads it


def run_loop(args, server, browser, seed, tools, to_page):
    width, height = args.size
    path = os.path.join(args.out, f"loop_{seed}.jsonl")
    shown = browser.do(seed, "open", seed=seed, steps=args.steps, width=width, height=height)
    LIVE[seed] = shown["state"]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [text_part(TASK.format(seed=seed)), image_part(shown["shot"], args.kind)]}]
    fields = {"tools": tools, "max_tokens": args.max_tokens}
    if args.session_prefix:
        fields["session_id"] = f"{args.session_prefix}-{seed}-{int(time.time())}"
    records, nudges, failures, previous, result, stop = [], 0, 0, None, None, "max calls"
    log = open(path, "w")
    for n in range(1, args.max_calls + 1):
        r = chat(server, server.body(messages, **fields), args.stream)
        message, usage = r["message"], r["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        record = {"loop": seed, "n": n, "at": shown["state"]["at"], "images": image_count(messages),
                  **{k: r[k] for k in ("status", "seconds", "ttft", "finish_reason", "timings", "bytes", "error", "stream_problems")},
                  "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached, "completion_tokens": usage.get("completion_tokens"),
                  "new_tokens": usage["prompt_tokens"] - (cached or 0) if usage.get("prompt_tokens") else None, "message": message, "calls": [], "nudge": False}
        records.append(record)
        if r["error"] or not message:
            failures += 1
            print(f"loop {seed} request {n}: status {r['status']}, {r['error']}", flush=True)
            log.write(json.dumps(record) + "\n")
            if failures == 3:
                stop = "3 failed requests in a row"
                break
            time.sleep(2)
            continue
        failures = 0
        messages.append(message)
        words = "\n".join(str(message.get(k) or "") for k in ("reasoning_content", "reasoning", "content"))
        calls = message.get("tool_calls") or []
        same = (words, [(c["function"]["name"], c["function"]["arguments"]) for c in calls])
        record["repeated_piece"] = repeated_piece(words + "\n" + "\n".join(c["function"]["arguments"] for c in calls))
        record["same_as_previous"], previous = same == previous, same
        for call in calls:
            name, arguments, problem = check_call(call, tools)
            if name == "click" and not problem:
                x, y = to_page(*(arguments["coordinate"] if "coordinate" in arguments else (arguments["x"], arguments["y"])))
                if not (0 <= x < width and 0 <= y < height):
                    problem = "the position is outside of the screenshot"
            entry = {"name": name, "arguments": arguments, "problem": problem}
            record["calls"].append(entry)
            answer = f"{name} is done. This is the page now."
            if problem:
                answer = "Error: " + problem
            elif name == "done":
                result = arguments["result"].strip()
            elif name == "read_page":
                answer = shown["text"]
            else:
                if name == "click":
                    shown = browser.do(seed, "click", x=x, y=y)
                elif name == "type_text":
                    shown = browser.do(seed, "type", text=arguments["text"])
                else:
                    shown = browser.do(seed, "scroll", dy=arguments["dy"])
                LIVE[seed] = shown["state"]
                entry["page"] = shown["state"]["last"]
            content = [text_part(answer)] + ([image_part(shown["shot"], args.kind)] if args.image_in == "tool" else [])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        if calls and args.image_in == "user" and result is None:
            messages.append({"role": "user", "content": [text_part("Attached image(s) from tool result:"), image_part(shown["shot"], args.kind)]})
        if args.save_shots:
            with open(os.path.join(args.out, f"loop_{seed}_{n:03}.{args.kind}"), "wb") as f:
                f.write(base64.b64decode(shown["shot"]))
        if not calls:
            nudges += 1
            record["nudge"] = True
            messages.append({"role": "user", "content": NUDGE})
        log.write(json.dumps(record) + "\n")
        log.flush()
        if result is not None:
            stop = "done"
            break
        if nudges > args.nudges:
            stop = "too many answers without a tool call"
            break
        if n % 10 == 0:
            print(f"loop {seed}: {n} requests, {shown['state']['at']} of {args.steps} steps right, {shown['state']['wrong']} wrong", flush=True)
    log.close()
    return {"seed": seed, "state": shown["state"], "records": records, "nudges": nudges, "result": result, "stop": stop, "file": path}


def summary(run, steps):
    records, state = run["records"], run["state"]
    good = [r for r in records if not r["error"]]
    clicks = [c["page"] for r in records for c in r["calls"] if c["name"] == "click" and c.get("page")]
    count = lambda test: sum(1 for r in records if test(r))
    middle = lambda rows, key: (lambda v: f"{statistics.median(v):.6g}" if v else "-")([r[key] for r in rows if r[key] is not None])
    top = lambda key: max((r[key] for r in good if r[key] is not None), default="-")
    print(f"\nloop {run['seed']}: ended with \"{run['stop']}\" after {len(records)} requests   ({run['file']})")
    print(f"  right steps        {state['at']} of {steps}")
    print(f"  wrong actions      {state['wrong']}, of these clicks {sum(c['ok'] is False for c in clicks)} of {len(clicks)}")
    print(f"  final result       {'CORRECT' if run['result'] == state['correct'] else 'WRONG'} (answer {run['result']}, page showed {state['shown']}, all right gives {state['correct']})")
    print(f"  errors             {count(lambda r: r['error'])} failed requests, {count(lambda r: r['stream_problems'])} bad streams, "
          f"{sum(1 for r in records for c in r['calls'] if c['problem'])} bad tool calls, {run['nudges']} answers without a call, {count(lambda r: r['finish_reason'] == 'length')} cut at max tokens")
    print(f"  repeated text      {count(lambda r: r.get('repeated_piece'))} answers, {count(lambda r: r.get('same_as_previous'))} equal to the answer before")
    print(f"  new prompt tokens  median {middle(good, 'new_tokens')}, max {top('new_tokens')}{'' if any(r['cached_tokens'] for r in good) else '  (no cached_tokens seen)'}")
    print(f"  prompt at the end  {top('prompt_tokens')} tokens, {top('images')} images, {top('bytes') / 1e6 if good else 0:.1f} MB request")
    print(f"  seconds per step   median {middle(good, 'seconds')}, max {top('seconds')}")
    for name, rows in (("first 5", good[:5]), ("last 5", good[-5:])):
        print(f"  {name:<18} seconds {middle(rows, 'seconds')}, first token {middle(rows, 'ttft')}, new prompt tokens {middle(rows, 'new_tokens')}, answer tokens {middle(rows, 'completion_tokens')} (medians)")
    return state["at"] == steps and run["result"] == state["correct"] and not count(lambda r: r["error"] or r["stream_problems"])


# ---------------------------------------------------------------- API cases

WEATHER = tool("get_weather", "Return the weather in one city. Call it once for each city; many calls in one answer are allowed.", city=("string", "city name"))
CLOCK = tool("get_time", "Return the time in one city.", city=("string", "city name"))


def png(width, height, row):
    """A PNG file. row(y) gives the RGB bytes of one line."""
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    packer = zlib.compressobj(1)
    packed = b"".join(packer.compress(b"\0" + row(y)) for y in range(height)) + packer.flush()
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", packed) + chunk(b"IEND", b"")


def run_cases(args, server):
    page = open(os.path.join(args.images, "small_text.png"), "rb").read()
    photo = open(os.path.join(args.images, "photo.jpg"), "rb").read()
    red = png(320, 200, lambda y: b"\xe0\x10\x10" * 320)
    fixed = {"temperature": 0, "max_tokens": args.max_tokens}
    user = lambda *parts: {"role": "user", "content": [text_part(p) if isinstance(p, str) else p for p in parts]}
    ask = lambda messages, stream=False, close_after=None, **more: chat(server, server.body(messages, **fixed, **more), stream, close_after)
    calls = lambda r: [(c["function"]["name"], c["function"]["arguments"]) for c in (r["message"] or {}).get("tool_calls") or []]
    said = lambda r: ((r["message"] or {}).get("content") or "").strip()
    show = lambda r: f"status {r['status']}, " + (r["error"] or f"calls {calls(r)}, text {said(r)[:120]!r}, finish {r['finish_reason']}")
    ok = lambda r: r["status"] == 200 and not r["error"]
    valid = lambda r, tools: ok(r) and calls(r) and all(check_call(c, tools)[2] is None for c in r["message"]["tool_calls"])
    failed = []

    def case(name, test):
        try:
            passed, reason = test()
        except Exception as e:
            passed, reason = False, f"{type(e).__name__}: {e}"
        print(f"{'PASS' if passed else 'FAIL'}  {name:<22} {reason}", flush=True)
        if not passed:
            failed.append(name)

    weather = [user("What is the weather in Oslo now? Use the tool.")]

    def choice_auto():
        r = ask(weather, tools=[WEATHER, CLOCK], tool_choice="auto")
        return valid(r, [WEATHER]), show(r)

    def choice_none():
        r = ask([user("Say hello in one short sentence.")], tools=[WEATHER, CLOCK], tool_choice="none")
        return ok(r) and not calls(r) and said(r) and not re.search(r"<tool_call|<function|\"arguments\"", said(r)), show(r)

    def choice_required():
        r = ask([user("Say hello.")], tools=[WEATHER, CLOCK], tool_choice="required")
        return valid(r, [WEATHER, CLOCK]), show(r)

    def choice_named():
        r = ask(weather, tools=[WEATHER, CLOCK], tool_choice={"type": "function", "function": {"name": "get_time"}})
        return valid(r, [CLOCK]), show(r)

    def two_calls():
        r = ask([user("What is the weather in Oslo and in Lima? Ask for both cities in one answer.")], tools=[WEATHER], tool_choice="auto", parallel_tool_calls=True)
        cities = {json.loads(a).get("city", "").split(",")[0] for _, a in calls(r)}
        ids = [c["id"] for c in (r["message"] or {}).get("tool_calls") or []]
        return valid(r, [WEATHER]) and cities == {"Oslo", "Lima"} and len(set(ids)) == len(ids), show(r)

    def tool_error():
        first = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "click", "arguments": '{"x": 3, "y": 3}'}}]}
        tools = loop_tools("pixels of the screenshot")
        r = ask([user("Click the link \"Weighbridge\" in the sidebar.", image_part(page)), first,
                 {"role": "tool", "tool_call_id": "call_1", "content": "Error: element not found"}], tools=tools)
        same = calls(r) and json.loads(calls(r)[0][1] or "{}") == {"x": 3, "y": 3}
        return valid(r, tools) and not same, show(r) + (" (the same call again)" if same else "")

    def client_close():
        history = [user("Look at this page.", image_part(page)), {"role": "assistant", "content": "I see a harbour registry."},
                   user("Write the numbers from 1 to 300 as words, one on each line.")]
        before = server.running()
        if before is None:
            return False, "/metrics has no *requests_running* gauge"
        r = ask(history, stream=True, close_after=10)
        start, during = time.time(), server.running()
        while (now := server.running()) > 0 and time.time() - start < 60:
            time.sleep(0.2)
        took = time.time() - start
        again = ask(history[:2] + [user("Which harbour is it? Answer in one line.")])
        return ok(r) and now == 0 and ok(again) and bool(said(again)), \
            f"running {before:g} before, {during:g} just after the close, {now:g} after {took:.1f} s; next request: {show(again)}"

    def is_red(r):
        return ok(r) and "red" in said(r).lower()

    def png_image():
        r = ask([user(image_part(red), "Which colour is this image? Answer with one word.")])
        s = ask([user(image_part(page), "Which extension does the crane office have? Answer with the number only.")])
        return is_red(r) and "2239" in said(s), f"red image: {show(r)}; page: {show(s)}"

    def jpeg_image():
        r = ask([user(image_part(photo, "jpeg"), "What is on this photo? Answer in one sentence.")])
        return ok(r) and re.search(r"building|crawler|sky|grass|platform|vehicle|cloud|nasa", said(r), re.I), show(r)

    def alive():
        r = ask([user(image_part(red), "Which colour is this image? Answer with one word.")])
        return is_red(r), "next request: " + show(r)

    def too_large():
        big = png(8000, 6000, lambda y: (b"\x10\x30\xe0" if y // 500 % 2 else b"\xf0\xf0\xf0") * 8000)
        r = ask([user(image_part(big), "Which colours does this image have?")])
        good, after = alive()
        return good and (ok(r) and bool(said(r)) or r["status"] in (400, 413) and len(r["error"]) > 20), f"{show(r)}, prompt {r['usage'].get('prompt_tokens')}, {r['seconds']} s; {after}"

    def broken_image():
        r = ask([user(image_part(page[:len(page) * 6 // 10]), "What is on this image?")])
        good, after = alive()
        return good and r["status"] == 400 and re.search(r"image|png", r["error"], re.I), f"{show(r)}; {after}"

    def no_image_after():
        r = ask([user(image_part(red), "Which colour is this image? One word.")])
        s = ask([user("What is 17 + 25? Answer with the number only.")])
        t = ask([user(image_part(red), "Which colour is this image? One word."), {"role": "assistant", "content": "Red."}, user("What is 17 + 25? Answer with the number only.")])
        return is_red(r) and "42" in said(s) and "42" in said(t), f"image: {show(r)}; no image: {show(s)}; old image and new text: {show(t)}"

    def same_image_twice():
        one = ask([user(image_part(page), "How many images do you see? Answer with the number only.")])
        two = ask([user(image_part(page), image_part(page), "How many images do you see? Answer with the number only.")])
        a, b = (r["usage"].get("prompt_tokens") or 0 for r in (one, two))
        return ok(one) and ok(two) and b > a * 1.5, f"prompt {a} tokens with one, {b} with two; {show(one)}; {show(two)}"

    def system_image():
        r = ask([{"role": "system", "content": [text_part("You are helpful."), image_part(red)]}, user("Say hello.")])
        return r["status"] == 400 and len(r["error"]) > 20, show(r)

    def stream_same():
        messages, tools = [user("Click the link \"Weighbridge\" in the sidebar.", image_part(page))], [click_tool("pixels of the screenshot")]
        plain, streamed = ask(messages, tools=tools), ask(messages, stream=True, tools=tools)
        same = calls(plain) == calls(streamed) and plain["finish_reason"] == streamed["finish_reason"]
        return valid(plain, tools) and valid(streamed, tools) and same and not streamed["stream_problems"], \
            f"plain: {show(plain)}; stream: {show(streamed)}, problems {streamed['stream_problems']}, usage {plain['usage'].get('completion_tokens')} and {streamed['usage'].get('completion_tokens')}"

    tests = [choice_auto, choice_none, choice_required, choice_named, two_calls, tool_error, client_close, png_image, jpeg_image, too_large,
             broken_image, no_image_after, same_image_twice, system_image, stream_same]
    chosen = [t for t in tests if not args.only or t.__name__ in args.only.split(",")]
    for test in chosen:
        case(test.__name__, test)
    print(f"{len(chosen) - len(failed)} of {len(chosen)} cases pass" + (f", failed: {', '.join(failed)}" if failed else ""))
    return not failed


# ---------------------------------------------------------------- the built-in server for the self test

def start_mock(answer):
    """An OpenAI-like server on a free local port. answer(body) gives (status, message or error text)."""
    state = {"running": 0, "prompts": {}}
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200, "text/plain", f"mock:num_requests_running {state['running']}\n".encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["running"] += 1
            try:
                self.complete(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with lock:
                    state["running"] -= 1

        def complete(self, body):
            status, message = answer(body)
            if status != 200:
                return self.send(status, "application/json", json.dumps({"error": {"message": message, "code": status}}).encode())
            text = json.dumps(body["messages"])
            prompt = image_count(body["messages"]) * 1000 + len(re.sub(r"base64,[^\"]*", "", text)) // 4
            who = json.dumps(body["messages"][:2])
            usage = {"prompt_tokens": prompt, "completion_tokens": len(json.dumps(message)) // 4, "prompt_tokens_details": {"cached_tokens": state["prompts"].get(who, 0)}}
            state["prompts"][who] = prompt
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            if not body.get("stream"):
                return self.send(200, "application/json", json.dumps({"choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}).encode())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            deltas = [{"role": "assistant"}]
            for key in ("reasoning_content", "content"):
                deltas += [{key: part} for part in re.findall(r"(?s).{1,7}", message.get(key) or "")]
            for i, call in enumerate(message.get("tool_calls") or []):
                deltas.append({"tool_calls": [{"index": i, "id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}}]})
                deltas += [{"tool_calls": [{"index": i, "function": {"arguments": part}}]} for part in re.findall(r"(?s).{1,3}", call["function"]["arguments"])]
            events = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
            events += [{"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}, {"choices": [], "usage": usage}]
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.001)
            self.wfile.write(b"data: [DONE]\n\n")

    mock = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=mock.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{mock.server_port}/v1"


def mock_call(name, arguments, number=0):
    return {"id": f"call_{time.time_ns()}_{number}", "type": "function", "function": {"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}


def bad_images(messages):
    """The error text for the images of a request, or None."""
    for m in messages:
        for part in m["content"] if isinstance(m["content"], list) else []:
            if part["type"] == "image_url":
                if m["role"] == "system":
                    return "a system message cannot have an image"
                data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                if data[:4] == b"\x89PNG" and data[-8:-4] != b"IEND":
                    return "the image cannot be read: the PNG file is cut"
    return None


def perfect_agent(to_model, faults):
    """answer() for start_mock: plays the loop from the page state in LIVE, and checks that the history is complete."""
    given = set()

    def answer(body):
        messages = body["messages"]
        problem = bad_images(messages)
        if problem:
            return 400, problem
        seed = int(re.search(r"Shift (\d+)\.", messages[1]["content"][0]["text"]).group(1))
        turns = [m for m in messages if m["role"] == "assistant"]
        asked = [c["id"] for m in turns for c in m.get("tool_calls") or []]
        replied = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        shots = image_count(messages)
        if asked != replied or shots != 1 + len(replied) or any(not m.get("reasoning_content") for m in turns):
            return 400, f"the history is not complete: {len(asked)} calls, {len(replied)} tool results, {shots} images"
        state, n = LIVE[seed], len(turns)
        step = state["next"]
        thought = f"Step {state['at'] + 1}: " + (step["say"] if step else "finish") + "."
        if state["finished"]:
            call = mock_call("done", {"result": state["shown"]})
        elif step["kind"] == "type":
            call = mock_call("type_text", {"text": step["text"]})
        elif step["kind"] == "scroll":
            call = mock_call("scroll", {"dy": round(step["rect"][1] - 300)})
        else:
            if not step["visible"]:
                return 400, f"the target {step['id']} is not visible"
            x, y, w, h = step["rect"]
            call = mock_call("click", dict(zip("xy", to_model(x + w / 2, y + h / 2))))
        message = {"role": "assistant", "content": None, "reasoning_content": thought, "tool_calls": [call]}
        if faults and (seed, n) not in given:
            given.add((seed, n))
            if n == 4:
                message["tool_calls"] = [mock_call("click", dict(zip("xy", to_model(300, 20))))]
            if n == 8:
                message = {"role": "assistant", "content": "I pressed the button.", "reasoning_content": thought}
            if n == 12:
                message["reasoning_content"] = "I must look at the newest screenshot of the page first. " * 5
            if n == 16:
                message["tool_calls"] = [mock_call("click", '{"x": 12, "y": ')]
            if n == 20:
                return 500, "a planned failure"
            if n == 24:
                message["tool_calls"] = [mock_call("click", dict(zip("xy", to_model(5000, 20))))]
        return 200, message
    return answer


def case_answers(body):
    """answer() for start_mock: the right behaviour in each API case."""
    problem = bad_images(body["messages"])
    if problem:
        return 400, problem
    content = body["messages"][-1]["content"]
    text = content if isinstance(content, str) else " ".join(p["text"] for p in content if p["type"] == "text")
    choice, tools = body.get("tool_choice", "auto"), [t["function"]["name"] for t in body.get("tools") or []]
    say = lambda t: (200, {"role": "assistant", "content": t})
    act = lambda *calls: (200, {"role": "assistant", "content": None, "tool_calls": [mock_call(*c, i) for i, c in enumerate(calls)]})
    cities = re.findall("Oslo|Lima", text)
    if isinstance(choice, dict):
        return act((choice["function"]["name"], {"city": "Oslo"}))
    if tools and choice != "none":
        return act(*[("get_weather", {"city": c}) for c in cities or ["Oslo"]]) if "get_weather" in tools else act(("click", {"x": 41, "y": 242}))
    for word, reply in {"colour": "Red.", "extension": "2239", "17 + 25": "42", "photo": "A crawler and a large building.", "numbers from": "one\ntwo\n" * 2000}.items():
        if word in text:
            return say(reply)
    return say("Hello.")


# ---------------------------------------------------------------- command line

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="default")
    p.add_argument("--api-key-env", help="name of the environment variable with the key")
    p.add_argument("--extra-json", type=json.loads, default={}, help="fields for each request body, for example '{\"temperature\": 0}'")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=float, default=900, help="seconds without data from the server")
    p.add_argument("--out", default="loop-out", help="folder for the JSON lines")
    p.add_argument("--playwright", help="folder of a playwright-core package")
    p.add_argument("--chrome", default="/usr/bin/google-chrome")
    p.add_argument("--size", type=wh, default=(1280, 800), help="viewport, 1280x800 or 1920x1200")
    p.add_argument("--steps", type=int, default=40, help="right steps of the task, a multiple of 8")
    p.add_argument("--max-calls", type=int, help="request limit of one loop (default: 1.5 x steps + 10)")
    p.add_argument("--loops", type=int, default=1, help="loops at the same time, each with its own seed")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--image-in", choices=["tool", "user"], default="tool", help="message that carries the new screenshot (user: a message after the tool message, as the pi agent sends it)")
    p.add_argument("--jpeg", type=int, default=0, help="screenshots as JPEG of this quality (default: PNG)")
    p.add_argument("--coord", choices=["pixel", "rel1000", "scaled"], default="pixel", help="form of the x, y that the model gives")
    p.add_argument("--coord-hint", help="text for the tool description (default: made from --coord; '' says nothing)")
    p.add_argument("--point", action="store_true", help="click takes one argument coordinate [x, y] and not x and y")
    p.add_argument("--scaled", type=wh, help="WxH of the image that the model sees, for --coord scaled")
    p.add_argument("--factor", type=int, default=32)
    p.add_argument("--max-pixels", type=int, help="pixel limit of the server, for --coord scaled without --scaled")
    p.add_argument("--session-prefix", help="send a session_id for each loop that starts with this")
    p.add_argument("--nudges", type=int, default=5, help="answers without a tool call that are allowed")
    p.add_argument("--save-shots", action="store_true", help="also save each screenshot")
    p.add_argument("--cases", action="store_true", help="run the API cases and not the loop")
    p.add_argument("--images", help="folder with small_text.png and photo.jpg, for --cases")
    p.add_argument("--only", help="names of cases, with commas")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-faults", action="store_true", help="the mock makes 6 planned mistakes, to prove that the checks see them")
    args = p.parse_args()

    args.kind = "jpeg" if args.jpeg else "png"
    width, height = args.size
    if args.coord == "scaled" and not (args.scaled or args.max_pixels):
        p.error("--coord scaled needs --scaled or --max-pixels")
    seen = {"pixel": args.size, "rel1000": (1000, 1000)}.get(args.coord) or args.scaled or scaled_size(width, height, args.factor, args.max_pixels)
    to_page = lambda x, y: (x * width / seen[0], y * height / seen[1])
    to_model = lambda x, y: (round(x * seen[0] / width), round(y * seen[1] / height))
    hint = args.coord_hint
    if hint is None:
        hint = "a number from 0 to 1000, relative to the width and the height of the screenshot" if args.coord == "rel1000" else f"pixels of the screenshot, which is {seen[0]} wide and {seen[1]} high"
    args.max_calls = args.max_calls or args.steps * 3 // 2 + 10

    if args.mock:
        args.base_url = start_mock(case_answers if args.cases else perfect_agent(to_model, args.mock_faults))
    server = Server(args.base_url, args.model, os.environ[args.api_key_env] if args.api_key_env else "", args.timeout, args.extra_json)
    if args.cases:
        sys.exit(0 if run_cases(args, server) else 1)

    os.makedirs(args.out, exist_ok=True)
    browser = Browser(args)
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.loops) as pool:
        runs = list(pool.map(lambda i: run_loop(args, server, browser, args.seed + i, loop_tools(hint, args.point), to_page), range(args.loops)))
    browser.close()
    good = [summary(run, args.steps) for run in runs]
    print(f"\n{sum(good)} of {len(good)} loops are all right, {time.time() - start:.0f} s in total")
    sys.exit(0 if all(good) else 1)


if __name__ == "__main__":
    main()
