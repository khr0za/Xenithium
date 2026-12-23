"""The models and options that the manager offers. All values come from models.json and options.json."""
import contextlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_CONTEXT = 4096


def load_config(path):
    """models.json with "$ROOT" replaced: the folder above the one of the file. It holds the builds, the models and the lock files."""
    with open(path) as f:
        return json.loads(f.read().replace("$ROOT", os.path.dirname(os.path.dirname(os.path.abspath(path)))))


def key_file():
    """The file with the API key: from the environment, else from local.env, else api.key in this folder."""
    found = None
    with contextlib.suppress(FileNotFoundError), open(os.path.join(HERE, "local.env")) as f:
        found = re.search(r'^KEY_FILE="?(.*?)"?$', f.read(), re.M)
    return os.environ.get("KEY_FILE") or (found[1] if found else os.path.join(HERE, "api.key"))


def variants(models):
    """One spec for each variant: {"<model>:<variant>": spec}. A model without "variants" keeps its own name as its id."""
    out = {}
    for root, base in models.items():
        base = {**base, "root": root, "variant": None, "default": True}
        listed = base.pop("variants", None)
        for i, (name, v) in enumerate((listed or {None: {}}).items()):
            spec = {**base, **v, "variant": name, "default": i == 0,
                    "env": {**base.get("env", {}), **v.get("env", {})}, "args": base.get("args", []) + v.get("args", [])}
            spec.setdefault("context_max", spec["context"])
            out[f"{root}:{name}" if name else root] = spec
    return out


class Catalog:
    def __init__(self, config):
        self.specs = variants(config["models"])
        self.names = {}  # Each name in lower case, and the ids that it can mean. The default variant is first.
        for i, s in self.specs.items():
            for name in (s["root"], *s.get("aliases", [])):
                self.names.setdefault(name.lower(), []).append(i)
                if s["variant"]:
                    self.names.setdefault(f"{name}:{s['variant']}".lower(), []).append(i)
        for name, ids in self.names.items():  # For example an abliterated version must never answer for the original.
            if len({self.specs[i]["root"] for i in ids}) > 1:
                raise ValueError(f"the name {name!r} in models.json means more than one model: {ids}")
        for i, s in self.specs.items():
            if s.get("coordinates") not in (("rel1000", "pixels") if s.get("images") else ("rel1000", "pixels", None)):
                raise ValueError(f"{i} in models.json needs \"coordinates\": \"rel1000\" or \"pixels\", because \"images\" is on or the value is wrong")
        with open(os.path.join(HERE, "options.json")) as f:
            self.options = json.load(f)

    def find(self, name):
        """The ids that a name can mean, or []."""
        return self.names.get(name.lower().rsplit("/", 1)[-1], []) if isinstance(name, str) else []

    def choose(self, ids, weight_quant=None, kv_format=None):
        """The id with these formats. A format that is not given keeps the value of the first id."""
        first = self.specs[ids[0]]
        want = [str(given or first.get(key)).lower() for given, key in ((weight_quant, "weight_quant"), (kv_format, "kv_format"))]
        siblings = [i for i, s in self.specs.items() if s["root"] == first["root"]]
        return next((i for i in siblings if [str(self.specs[i].get(k)).lower() for k in ("weight_quant", "kv_format")] == want), None)

    def option_list(self, model=None):
        """The options of one variant, or of all models. Then "defaults" and "models" say what differs."""
        if model:
            return [{**o, **self.for_model(o, model)} for o in self.options if self.for_model(o, model) is not None]
        out, firsts = [], {s["root"]: i for i, s in self.specs.items() if s["default"]}
        for o in self.options:
            own = {root: d for root, i in firsts.items() if (d := self.for_model(o, i)) is not None}
            row = dict(o)
            if len(own) < len(firsts):
                row["models"] = list(own)
            if any("default" in d for d in own.values()):
                row["defaults"] = {root: d.get("default", o["default"]) for root, d in own.items()}
            if o["choices"] == []:
                row["choices"] = list(dict.fromkeys(c for d in own.values() for c in d["choices"]))
            if o["key"] == "context":
                row["max"] = max(d["max"] for d in own.values())
            out.append(row)
        return out

    def for_model(self, option, model):
        """What this model changes in the option. None: the model does not take it."""
        spec, key = self.specs[model], option["key"]
        siblings = [s for s in self.specs.values() if s["root"] == spec["root"]]
        change = {"default": spec["request_defaults"][key]} if key in spec.get("request_defaults", {}) else {}
        if key == "thinking":
            return change if spec.get("thinking_switch") else None
        if key == "reasoning_effort":
            return {**change, "choices": spec["efforts"]} if spec.get("efforts") else None
        if key in ("weight_quant", "kv_format"):
            return {"default": spec.get(key), "choices": list(dict.fromkeys(s.get(key) for s in siblings if s.get(key)))}
        if key == "context":
            return {"default": spec["context"], "max": spec["context_max"], "min": min(MIN_CONTEXT, spec["context_max"])}
        if key == "max_tokens":
            return {"max": spec["context_max"]}
        if key == "drafter" and "drafter_off" not in spec:
            return None
        if key in ("slot", "slots") and spec["slots"] == 4:
            return {"default": 4, "choices": [4]} if key == "slots" else None
        return change

    def entry(self, i):
        """The fixed part of a model's entry in GET /v1/models."""
        s = self.specs[i]
        return {"id": i, "object": "model", "created": 0, "owned_by": "local", "root": s["root"], "name": s.get("name", s["root"]),
                "variant": s["variant"], "default": s["default"], "kv_store": bool(s.get("kv_store")), "saved_chats": bool(s.get("kv_store")), "aliases": s.get("aliases", []),
                "weight_quant": s.get("weight_quant"), "kv_format": s.get("kv_format"), "context_max": s["context_max"], "context_note": s.get("context_note"),
                "cards_needed": 2 * s["slots"], "slots_needed": s["slots"], "max_streams": s.get("max_streams"), "images": s.get("images", False), "coordinates": s.get("coordinates"),
                "tools": s.get("tools", False), "abliterated": s.get("abliterated", False),
                "kld": s.get("kld"), "speed": s.get("speed"), "kv_limit_tokens": s.get("kv_limit_tokens"), "long_chats": s.get("long_chats"),
                "available": "unavailable" not in s, "unavailable_reason": s.get("unavailable"), "loads_on_request": s["slots"] != 4}
