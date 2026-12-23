"""Give the saved chats of one model another model name, after the inference API renamed the model.

`python3 rename_model.py config.json <old> <new>` only shows what changes. `--apply` makes a copy of the chats first and then changes them.
A name without a variant, for example `muse-1.5`, means all its variants: `muse-1.5:w8-bf16` becomes `<new>:w8-bf16`.
"""
import json
import os
import sys
import time

from api import Api
from store import Store


def rename(store, old, new, offered, apply=False):
    """Gives the changes as (from, to, number of chats, number of answers). Changes nothing if the API does not offer a new name."""
    changes = []
    for (model,) in {(r["model"],) for table in ("chats", "messages") for r in store.rows(f"SELECT DISTINCT model FROM {table} WHERE model IS NOT NULL")}:
        if model == old or model.startswith(old + ":"):
            count = [store.rows(f"SELECT count(*) AS n FROM {table} WHERE model = ?", model)[0]["n"] for table in ("chats", "messages")]
            changes.append((model, new + model[len(old):], *count))
    missing = [to for _, to, *_ in changes if to not in offered]
    if missing:
        raise SystemExit(f"Nothing changed. The API does not offer {', '.join(missing)}.")
    if apply and changes:
        copy = store.copy_to(os.path.join(store.folder, "backups", time.strftime("before-rename-%Y%m%d-%H%M%S.db")))
        print("copy of the chats:", copy)
        with store.lock:
            store.run("BEGIN IMMEDIATE")
            for was, to, *_ in changes:
                for table in ("chats", "messages"):
                    store.run(f"UPDATE {table} SET model = ? WHERE model = ?", to, was)
            store.run("COMMIT")
    return changes


if __name__ == "__main__":
    config_file, old_name, new_name = [a for a in sys.argv[1:] if a != "--apply"]
    with open(config_file) as f:
        config = json.load(f)
    with open(config["api_key_file"]) as f:
        models = Api(config["api_urls"], f.read().strip()).fresh("/manager/state", 2)["models"]
    for m in models:
        print("the API offers", m["id"], "(uncensored)" if m.get("abliterated") else "")
    really = "--apply" in sys.argv
    for was, to, chats, answers in rename(Store(config["data"], serves=False), old_name, new_name, {m["id"] for m in models}, really):
        print("changed" if really else "would change", f"{was} -> {to}: {chats} chats, {answers} answers")
