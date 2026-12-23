"""One answer that is being written. It runs on the server, so it goes on when the phone locks or the page closes.

A page follows a run by number: it asks for the events after the last one that it has.
"""
import threading
import time

from api import ApiError


class Run:
    def __init__(self, store, api, chat, message, make_body, thoughts):
        self.store, self.api, self.chat, self.message, self.make_body = store, api, chat, message, make_body
        self.thoughts = thoughts  # From the answer that this one continues.
        self.events, self.more = [], threading.Condition()
        self.done, self.stopped, self.stream = False, False, None

    def emit(self, kind, **data):
        with self.more:
            self.events.append({"kind": kind, **data})
            self.done = self.done or kind == "done"
            self.more.notify_all()

    def after(self, start, wait):
        """The events after number `start`. Waits up to `wait` seconds for the first one."""
        with self.more:
            self.more.wait_for(lambda: len(self.events) > start or self.done, wait)
            return self.events[start:], self.done

    def stop(self):
        self.stopped = True
        if self.stream:
            self.stream.close()

    def work(self):
        text, thinking, stats, error = [], [self.thoughts + "\n\n"] if self.thoughts else [], {}, None
        began, first, thinks, thought = time.monotonic(), None, None, 0  # `thought`: seconds of thinking.
        try:
            self.stream = self.api.chat(self.make_body())
            if not self.stopped:
                for kind, value in self.stream:
                    if kind in ("text", "thinking"):
                        first = first or time.monotonic()
                        (text if kind == "text" else thinking).append(value)
                        if kind == "thinking":
                            thinks = thinks or time.monotonic()
                            thought = round(time.monotonic() - thinks, 1)
                            self.emit(kind, text=value, seconds=thought)
                        else:
                            self.emit(kind, text=value)
                    elif kind == "status":
                        self.emit("status", text=value)
                    elif kind == "stats":
                        stats.update(value)
                    if self.stopped:
                        break
        except ApiError as e:
            error = str(e)
        except Exception as e:  # The page must always get an end. The log gets the type only, never chat text.
            print(f"chat_site: an answer failed: {type(e).__name__}", flush=True)
            error = "The site had an error. Try again."
        if self.stopped:
            error, stats["stopped"] = None, True
        if first:
            stats.setdefault("ttft_ms", round((first - began) * 1000))
        if thinks:
            stats["thinking_s"] = thought
        self.store.finish(self.message, "".join(text), "".join(thinking), stats, error)
        self.emit("done", stats=stats, error=error)


class Runs:
    def __init__(self, store, api):
        self.store, self.api = store, api
        self.lock, self.live = threading.Lock(), {}

    def start(self, chat, message, make_body, thoughts=""):
        run = Run(self.store, self.api, chat, message, make_body, thoughts)
        with self.lock:
            self.live[chat] = run
        threading.Thread(target=self.work, args=(run,), daemon=True).start()

    def work(self, run):
        run.work()
        time.sleep(60)  # A page that lost its connection can still read the end.
        with self.lock:
            if self.live.get(run.chat) is run:
                del self.live[run.chat]

    def get(self, chat):
        with self.lock:
            return self.live.get(chat)

    def busy(self, chat):
        run = self.get(chat)
        return run is not None and not run.done
