"""Which slot served a session last, and what its last answer said. No chat text. The engine keeps the KV cache itself."""
import json
import os
import re
import time

VALID = re.compile(r"[A-Za-z0-9._:@-]{1,128}")


def now_ms():
    return int(time.time() * 1000)


class Sessions:
    """The caller holds the manager's lock for each call."""

    def __init__(self, path, keep_days):
        self.path, self.keep_days, self.dirty = path, keep_days, False
        self.asked = {}  # {id: (the model name that the client sent, the folder of its weights)}, until used() writes it into the row
        self.rows, self.pending = {}, {}  # {id: row}, and {model: [ids whose cache the engine must still delete]}
        if os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            self.rows, self.pending = saved["sessions"], saved["pending"]

    def home(self, sid, model):
        row = self.rows.get(sid)
        return row["slot"] if row and row["model"] == model else None

    def used(self, sid, model, slot):
        row = self.rows.setdefault(sid, {"models": [], "tokens": None, "last_cached_tokens": None, "turns": 0})
        if model not in row["models"]:
            row["models"].append(model)
        if row.get("model") != model:
            row.update(tokens=None, last_cached_tokens=None)
            row.pop("stored", None)
        row.update(model=model, slot=slot, last_used_at_ms=now_ms())
        if sid in self.asked:
            row["asked"], row["path"] = self.asked.pop(sid)
        self.dirty = True

    def answered(self, sid, tokens, cached, stored):
        if row := self.rows.get(sid):
            row.update(tokens=tokens, last_cached_tokens=cached, turns=row["turns"] + 1, last_used_at_ms=now_ms())
            if stored:
                row["stored"] = True
            self.dirty = True

    def expires(self, row):
        return row["last_used_at_ms"] + self.keep_days * 86_400_000

    def save(self):
        """The old sessions leave here too."""
        for sid in [s for s, r in self.rows.items() if self.expires(r) < now_ms()]:
            del self.rows[sid]
            self.dirty = True
        if self.dirty:
            with open(self.path + ".tmp", "w") as f:
                json.dump({"sessions": self.rows, "pending": self.pending}, f)
            os.replace(self.path + ".tmp", self.path)
            self.dirty = False
