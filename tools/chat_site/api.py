"""The client of the inference API (tools/slot_manager/API.md). It gives the page the few fields that the page shows."""
import base64
import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.parse

from machine import machine

DOWN = "%s does not answer now: it is off, or its model server does not run. Your chats are safe here, and the page connects by itself when it is back."
MESSAGES = {  # The API's own message follows where it helps.
    "authentication_error": "The site's API key is wrong. Put the correct key in the site's key file.",
    "queue_full": "Too many requests wait for this model. Try again in a minute.",
    "stopping": "The inference server stops or restarts now. Try again in a minute.",
    "wrong_owner_key": "The model server does not know the site's owner key, so the site cannot take cards back.",
    "take_back_off": "The model server has “Take back” switched off now.",
    "gpus_locked": "A benchmark or a test uses the cards now. Try again later.",
}
WITH_REASON = {"slots_busy": "No cards are free for this model.", "load_failed": "The model did not load.",
               "model_not_available": "This model is not available.", "no_answer": "The model stopped."}
COMMON = ("system", "thinking", "temperature", "top_p", "max_tokens")
MAX_TOKENS = 32000  # The usual limit of one answer. It ends a model that thinks without an end.
NOTES = """

(You thought about this before, and your token limit ended it. Your thoughts so far:
<thoughts>
%s
</thoughts>
Do not start again. Use these thoughts and write the answer now.)"""
SYSTEM = {"key": "system", "label": "System prompt", "scope": "request", "type": "text", "default": None, "choices": None,
          "help": "Text that the model reads before the chat. Use it for a role or for rules."}


class ApiError(Exception):
    def __init__(self, message, kind="error", body=None):
        super().__init__(message)
        self.kind, self.body = kind, body or {}


def plain(text, names):
    """The API's words for a person: cards in place of slots, names in place of ids, and no process numbers."""
    def slot(m):
        n, state, note = int(m[1]), m[2], m[3] or ""
        what = {"external": "another program uses them", "reserved": f"reserved: {note}" if note else "reserved"}.get(state, f"{names.get(note, note)} {state}".strip())
        return f"cards {2 * n} and {2 * n + 1}: {what}"
    text = re.sub(r"^no (?:slot|cards) .*?\. (?=slot \d)", "", text)  # The site's own words before the list say this.
    text = re.sub(r"slot (\d): (\w+)(?: \((.*?)\))?(?=;|$)", slot, text)
    for model, name in names.items():
        text = text.replace(model, name)
    text = re.sub(r"\bslot\b", "pair of cards", text)
    return re.sub(r"(^|\. )([a-z])", lambda m: m[1] + m[2].upper(), re.sub(r"[;.] cards (?=\d)", "\nCards ", text))


def api_error(body, names=None):
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    kind, message = str(error.get("type", "error")), str(error.get("message") or "The inference API had an error.")
    if kind in WITH_REASON:
        reason = plain(message, names or {})
        chosen = kind == "slots_busy" and re.search(r"^Cards .*: free$", reason, re.M)
        message = ("The cards that you chose are in use." if chosen else WITH_REASON[kind]) + ("\n" if re.match(r"Cards \d", reason) else " ") + reason
    return ApiError(MESSAGES.get(kind, message), kind, body if isinstance(body, dict) else None)


def status_text(status, names):
    """The status comment of a request that waits, as a sentence."""
    name = names.get(status.get("model"), status.get("model") or "The model")
    if status.get("state") == "queued":
        return f"Your place in the queue: {status.get('place')} of {status.get('of')}."
    if status.get("stage") in ("waiting", "waiting_for_cards", "unloading"):
        return f"{name} waits for free cards and then starts by itself.\n{plain(status.get('detail') or '', names)}".strip()
    percent, left = status.get("percent"), status.get("left_s")
    return f"{name} loads now." + (f" {percent:.0f} %." if percent is not None else "") + (f" About {left:.0f} seconds left." if left else "")


class ChatStream:
    """The answer to one chat request: pairs of a kind and a value. `close` works from another thread."""

    def __init__(self, api, body):
        self.api, self.body, self.conn, self.sock, self.closed = api, body, None, None, False

    def close(self):
        self.closed = True
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # The API closed it first.

    def __iter__(self):
        try:
            yield from self.read()
        except ApiError as e:
            was = e.kind == "model_changed" and (e.body.get("was") or e.body["error"].get("was"))
            if was:  # The name means another model now. The chat stays on the model that it began with.
                self.body["model"] = was
            # The API refuses a limit that is larger than the rest of the context. Without a limit it uses the rest.
            elif "maximum context length" not in str(e) or not self.body.pop("max_tokens", None):
                raise
            if self.closed:
                raise
            yield from self.read()

    def read(self):
        try:
            self.conn = self.api.connect(300)
            self.sock = self.conn.sock  # The connection forgets its socket when the answer begins.
            if self.closed:
                return
            self.conn.request("POST", "/v1/chat/completions", json.dumps(self.body), self.api.headers)
            answer = self.conn.getresponse()
            if answer.status != 200:
                raise api_error(self.api.read_json(answer), self.api.names)
            stats = {}
            for line in answer:
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith(": status "):
                    yield "status", status_text(json.loads(line[9:]), self.api.names)
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    yield "stats", stats
                    return
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise api_error(chunk, self.api.names)
                usage, timings = chunk.get("usage") or {}, chunk.get("timings") or {}
                if usage:
                    stats["prompt"], stats["tokens"] = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
                    stats["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    stats["cache_source"] = (usage.get("prompt_tokens_details") or {}).get("cache_source")
                if timings:
                    stats["ttft_ms"], stats["speed"] = timings.get("ttft_ms"), timings.get("predicted_per_second")
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason"):
                        stats["finish"] = choice["finish_reason"]
                    if thinking := delta.get("reasoning") or delta.get("reasoning_content"):
                        yield "thinking", thinking
                    if delta.get("content"):
                        yield "text", delta["content"]
            raise ApiError("The connection to the model stopped before the end of the answer.")
        except (OSError, http.client.HTTPException) as e:
            raise ApiError(self.api.down, "down") from e
        finally:
            if self.conn:
                self.conn.close()
            self.api.changed()


class Api:
    def __init__(self, urls, key, owner_key=None, computer="The computer", seen=None):
        self.down = DOWN % computer
        self.failed, self.trying = None, False  # The time of the last call without an answer.
        self.addresses = [urllib.parse.urlsplit(url) for url in urls]  # The one that answered last is the first.
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.owner_key = owner_key  # Only for `take_back`: it shows that the call comes from the site and not from an agent.
        self.names = {}  # The name of each model id, for the messages.
        self.lock, self.kept = threading.Lock(), {}
        self.seen = seen  # An empty file: its time is `answered` after a restart of the site.
        self.answered = os.path.getmtime(seen) if seen and os.path.exists(seen) else None  # The time of the last state that the API gave.

    def connect(self, timeout):
        """An open connection to the first address that answers."""
        for address in list(self.addresses):
            conn = http.client.HTTPConnection(address.hostname, address.port or 80, timeout=2)
            try:
                conn.connect()
            except OSError as e:
                error = e
                continue
            conn.sock.settimeout(timeout)
            if address != self.addresses[0]:
                self.addresses = [address] + [a for a in self.addresses if a != address]
                print(f"chat_site: the API answers at {address.netloc} now", flush=True)
            return conn
        raise error

    @staticmethod
    def read_json(answer):
        try:
            return json.loads(answer.read())
        except ValueError:
            return {}

    def call(self, method, path, body=None, timeout=8, **headers):
        conn = None
        try:
            conn = self.connect(timeout)
            conn.request(method, path, None if body is None else json.dumps(body), {**self.headers, **headers})
            answer = conn.getresponse()
            data = self.read_json(answer)
        except (OSError, http.client.HTTPException) as e:
            raise ApiError(self.down, "down") from e
        finally:
            if conn:
                conn.close()
        if answer.status >= 400:
            raise api_error(data, self.names)
        return data

    def fresh(self, path, seconds):
        """A GET whose answer is kept for some seconds: all open pages share it."""
        with self.lock:
            at, data = self.kept.get(path, (0, None))
            if data is None or time.monotonic() - at > seconds:
                since = time.monotonic() - self.failed if self.failed else 60
                if since < 30:  # A computer that is off answers nothing for seconds, so no page waits for it: one thread tries again.
                    if since > 3 and not self.trying:
                        self.trying = True
                        threading.Thread(target=self.try_again, daemon=True).start()
                    raise ApiError(self.down, "down")
                data = self.read(path)
            return data

    def read(self, path):
        try:
            data = self.call("GET", path)
        except ApiError as e:
            self.failed = time.monotonic() if e.kind == "down" else None
            raise
        self.failed, self.kept[path] = None, (time.monotonic(), data)
        if path == "/manager/state":
            self.answered = time.time()
            if self.seen:
                open(self.seen, "w").close()
        return data

    def try_again(self):
        try:
            self.read("/manager/state")
        except ApiError:
            pass
        finally:
            self.trying = False

    # ---- for the page

    def state(self):
        try:
            state = self.fresh("/manager/state", 2)
        except ApiError as e:  # `not_found`: a model server without these calls runs on the port.
            return {"ok": False, "message": self.down if e.kind in ("error", "not_found") else str(e), "models": [], "machine": None, "answered": self.answered}
        slots = state["slots"]
        self.names = {m["id"]: f"{m['name']} {m['weight_quant']} {m['kv_format']}" for m in state["models"]}
        models = [self.model(m, [s for s in slots if s["model"] == m["id"]], self.names) for m in state["models"]]
        # `age`: the page asks again when the API can be asked again.
        return {"ok": True, "models": models, "machine": {**machine(state, {m["id"]: m for m in models}), "take_back": self.can_take_back(state)}, "answered": self.answered, "age": round(time.time() - self.answered, 2)}

    def options(self, model):
        """All options of one model, with its own defaults and choices."""
        found = self.fresh("/manager/options?model=" + urllib.parse.quote(model, safe=""), 60)["options"]
        notes = {m["id"]: m.get("context_note") for m in self.fresh("/manager/state", 2)["models"]}
        return [{**self.option(o), "warning": notes.get(model) if o["key"] == "context" else None} for o in [SYSTEM, *found]]

    @staticmethod
    def model(m, slots, names):
        progress, speed = m.get("progress"), (m.get("speed") or {}).get("streams") or {}
        words = {"waiting": "It waits for running requests", "unloading": "Another model unloads", "loading": "It loads"}
        ends = [s["unload_in_s"] for s in slots if s.get("unload_in_s") is not None]
        return {
            "id": m["id"], "aliases": m.get("aliases") or [], "root": m.get("root", m["id"]), "title": m["name"], "name": names[m["id"]],
            "quant": m["weight_quant"], "kv": m["kv_format"], "default": m.get("default", False),
            "context": m["context"], "drafter": m.get("drafter"), "images": m.get("images") is True,
            "uncensored": m.get("abliterated") is True,
            "kld": (m.get("kld") or {}).get("value"), "kld_unit": (m.get("kld") or {}).get("unit"), "speed": speed.get("1"),
            "chat_speed": (m.get("speed") or {}).get("normal_chat"),
            "long_chats": m.get("long_chats"),
            "live_speed": sum((s.get("tokens_per_s") or {}).get("answer") or 0 for s in slots),
            "cards_needed": m["cards_needed"], "cards": sorted(c for s in slots for c in s["cards"]), "state": m["state"],
            "loads_on_request": m.get("loads_on_request", True),
            "available": m["available"], "why": m.get("unavailable_reason"), "waiting": m.get("waiting", 0),
            "unload_in_s": max(ends, default=None), "error": plain((m.get("last_error") or {}).get("message") or "", names),
            "progress": progress and {"percent": progress["percent"], "left_s": progress["left_s"],
                                      "waits_for_cards": progress["stage"] == "waiting_for_cards",
                                      "text": plain(progress.get("detail") or "", names) or words.get(progress["stage"], progress["stage"])}}

    @staticmethod
    def option(o):
        if o["key"] == "slot":  # The page speaks of cards only.
            choices = [{"value": c, "label": "Automatic" if c == "auto" else f"Cards {2 * c} and {2 * c + 1}"} for c in o["choices"]]
            return {**o, "label": "Cards", "help": "The pair of cards for the model.", "common": False, "choices": choices}
        if o["key"] == "max_tokens":
            o = {**o, "default": MAX_TOKENS, "help": "The answer stops at this length, and thinking counts too. If less of the context is free, the rest of the context is the limit."}
        return {"min": None, "max": None, "step": None, "help": "", **o, "common": o["key"] in COMMON,
                "type": "list" if o["type"] == "text_list" else o["type"],
                "choices": o.get("choices") and [{"value": c, "label": str(c)} for c in o["choices"]]}

    def caches(self, sessions):
        """For each session key: is its KV cache there, for which model, and until when. None if the API does not say."""
        try:
            known = {s["id"]: s for s in self.fresh("/manager/sessions", 5)["sessions"]}
        except ApiError:
            return [None] * len(sessions)
        return [{"state": known[s]["cache"], "model": known[s]["model"], "until": known[s]["expires_at_ms"] / 1000}
                if s in known and known[s].get("expires_at_ms") else {"state": "none"} for s in sessions]  # No time yet: the first answer of the session just ended.

    def forget(self, session):
        """Delete the KV cache of a deleted chat. If the API is down, the cache ends by itself after 14 days."""
        try:
            self.call("DELETE", "/manager/sessions/" + urllib.parse.quote(session, safe=""))
        except ApiError:
            pass

    # ---- models

    def cancel(self, data):
        """End a load that waits for cards."""
        answer = self.call("POST", "/manager/cancel", {"model": data.get("model")}, 30)
        self.changed()
        return {"result": answer.get("result")}

    def load(self, data, priority="chat"):
        """Start a load. With `wait_for_cards` it waits while another program has the cards. Without `confirm` it answers with the models that must unload first, and changes nothing."""
        body = {**data.get("options", {}), "model": data.get("model"), "confirm": data.get("confirm") is True, "wait": False,
                "dry_run": data.get("dry_run") is True, "wait_for_cards": data.get("wait_for_cards") is True}
        try:
            answer = self.call("POST", "/manager/load", body, 30, **{"X-Priority": priority})
        except ApiError as e:
            if e.kind != "confirm_needed":
                raise
            answer = {**e.body, "result": "confirm_needed"}
        return self.must_unload(answer)

    def unload(self, data, priority="chat"):
        body = {"model": data.get("model"), "confirm": data.get("confirm") is True, "wait": False}
        try:
            answer = self.call("POST", "/manager/unload", body, 30, **{"X-Priority": priority})
        except ApiError as e:
            if e.kind != "confirm_needed":
                raise
            answer = {**e.body, "result": "confirm_needed"}
        return self.must_unload(answer)

    def can_take_back(self, state):
        """Without holds, without the site's owner key, or if the API does not know that key, the page has no button."""
        try:
            return bool(state.get("holds") and self.owner_key and (self.fresh("/manager/holds", 30).get("rules") or {}).get("take_back"))
        except ApiError:
            return False

    def take_back(self, hold):
        """End a hold of cards. Its program gets some seconds to stop."""
        answer = self.call("POST", f"/manager/holds/{urllib.parse.quote(str(hold), safe='')}/take_back", {}, 30, **{"X-Owner-Key": self.owner_key or ""})
        self.changed()
        return {"release_by": ((answer.get("handoff") or {}).get("release_by_ms") or 0) / 1000 or None}

    def changed(self):
        """The kept state is old now."""
        with self.lock:
            self.kept.pop("/manager/state", None)
            self.kept.pop("/manager/sessions", None)

    def must_unload(self, answer):
        self.changed()
        return {"result": answer.get("result"), "unloads": [
            {"id": m["id"], "name": self.names.get(m["id"], m["id"]), "running": m.get("running", 0) + m.get("waiting", 0)}
            for m in answer.get("must_unload") or []]}

    # ---- answers

    @staticmethod
    def less_thinking(options):
        """The setting that stops or shortens the thinking of a model. Empty if it has none."""
        known = {o["key"]: o.get("choices") or [] for o in options}
        low = [c for c in ("none", "minimal", "low") if c in known.get("reasoning_effort", [])]
        return {"thinking": False} if "thinking" in known else {"reasoning_effort": low[0]} if low else {}

    def chat_body(self, chat, history, image, less=False, thoughts="", priority="chat"):
        """The request for the next answer. `history` ends with the user's message, and `image` gives an image by its id.

        `less`: with less thinking. `thoughts`: the thoughts of an answer that ended before its text."""
        if not chat["model"]:  # The page had no list of models when the chat began.
            raise ApiError("Select a model first.")
        known = self.fresh("/manager/options?model=" + urllib.parse.quote(chat["model"], safe=""), 60)["options"]
        scopes = {o["key"]: o["scope"] for o in known}
        sees = any(chat["model"] in (m["id"], *(m.get("aliases") or [])) and m.get("images") is True for m in self.fresh("/manager/state", 2)["models"])
        options = {"max_tokens": MAX_TOKENS, **chat["options"], **(self.less_thinking(known) if less else {})}
        messages = [{"role": "system", "content": options["system"]}] if options.get("system") else []
        for m in history:
            if m["role"] == "assistant":
                if m["text"]:
                    messages.append({"role": "assistant", "content": m["text"], **({"reasoning": m["thinking"]} if m["thinking"] else {})})
            elif m["images"] and sees:
                parts = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
                         for mime, data in map(image, m["images"])]
                messages.append({"role": "user", "content": parts + [{"type": "text", "text": m["text"]}]})
            else:
                messages.append({"role": "user", "content": m["text"] or "(an image that this model cannot see)"})
        if thoughts:
            last = messages[-1]
            last["content"] = last["content"] + NOTES % thoughts if isinstance(last["content"], str) else [*last["content"], {"type": "text", "text": NOTES % thoughts}]
        return {**{k: v for k, v in options.items() if scopes.get(k) == "request"}, "model": chat["model"], "messages": messages,
                "session_id": chat["session_key"], "priority": priority, "stream": True, "stream_options": {"include_usage": True}}

    def chat(self, body):
        return ChatStream(self, body)
