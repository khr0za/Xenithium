"""The chats, in one SQLite file. Standard library only.

A chat is a tree: a new answer or an edited message is a new branch, and the old one stays. `head` is the last message of
the branch that the page shows. The file, its folder and its copies are readable by the service's user only.
"""
import datetime
import json
import os
import re
import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, session_key TEXT NOT NULL, model TEXT, options TEXT NOT NULL DEFAULT '{}',
  head INTEGER, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE, parent INTEGER,
  role TEXT NOT NULL, text TEXT NOT NULL, thinking TEXT NOT NULL DEFAULT '', images TEXT NOT NULL DEFAULT '[]',
  model TEXT, stats TEXT NOT NULL DEFAULT '{}', error TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat, parent);
CREATE TABLE IF NOT EXISTS images (
  id TEXT PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE, mime TEXT NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
NEW_TITLE = "New chat"


class Store:
    def __init__(self, folder, serves=True):
        """`serves`: this is the site's server. A tool beside it must not end the answers that the server writes."""
        self.folder = folder
        os.makedirs(folder, mode=0o700, exist_ok=True)
        os.chmod(folder, 0o700)
        os.umask(0o077)  # SQLite makes its -wal and -shm files, and the copies, with this mask.
        self.path = os.path.join(folder, "chats.db")
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        os.chmod(self.path, 0o600)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;" + SCHEMA)

        if serves:
            self.run("UPDATE messages SET error = 'The site restarted before the answer was complete.'"
                     " WHERE role = 'assistant' AND error IS NULL AND stats = '{}'")  # `finish` always gives a stat or an error.

    def rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def run(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args)

    # ---- chats

    def create(self, model=None, options=None):
        now, chat = time.time(), uuid.uuid4().hex
        self.run("INSERT INTO chats VALUES (?,?,?,?,?,NULL,?,?)", chat, NEW_TITLE, "chat-" + uuid.uuid4().hex, model,
                 json.dumps(self.defaults() if options is None else options), now, now)
        return chat

    def chats(self, search=""):
        """Newest first. A search looks in the titles and in all messages."""
        like = "%" + re.sub(r"([\\%_])", r"\\\1", search) + "%"
        return self.rows(
            "SELECT id, title, model, session_key, updated FROM chats c WHERE ?1 = '%%' OR title LIKE ?1 ESCAPE '\\' OR EXISTS"
            " (SELECT 1 FROM messages m WHERE m.chat = c.id AND m.text LIKE ?1 ESCAPE '\\') ORDER BY updated DESC", like)

    def chat(self, chat):
        found = self.rows("SELECT * FROM chats WHERE id = ?", chat)
        if not found:
            return None
        found[0]["options"] = json.loads(found[0]["options"])
        return found[0]

    def change(self, chat, **fields):
        for name, value in fields.items():
            if name not in ("title", "model", "options", "head", "updated"):
                raise ValueError(name)
            self.run(f"UPDATE chats SET {name} = ? WHERE id = ?", json.dumps(value) if name == "options" else value, chat)

    def delete(self, chat):
        self.run("DELETE FROM chats WHERE id = ?", chat)

    # ---- messages

    def add(self, chat, parent, role, text, images=(), model=None):
        """Append a message after `parent`, and show its branch."""
        with self.lock:
            now = time.time()
            message = self.run("INSERT INTO messages (chat, parent, role, text, images, model, created) VALUES (?,?,?,?,?,?,?)",
                               chat, parent, role, text, json.dumps(list(images)), model, now).lastrowid
            self.change(chat, head=message, updated=now)
            if role == "user" and self.chat(chat)["title"] == NEW_TITLE:
                title = " ".join(text.split())
                self.change(chat, title=(title[:57] + "…" if len(title) > 58 else title) or "Image")
            return message

    def finish(self, message, text, thinking, stats, error=None):
        with self.lock:
            self.run("UPDATE messages SET text = ?, thinking = ?, stats = ?, error = ? WHERE id = ?",
                     text, thinking, json.dumps(stats), error, message)
            self.run("UPDATE chats SET updated = ? WHERE id = (SELECT chat FROM messages WHERE id = ?)", time.time(), message)

    def by_session(self, session):
        found = self.rows("SELECT id, title FROM chats WHERE session_key = ?", session)
        return found[0] if found else None

    def message(self, chat, message):
        found = self.rows("SELECT * FROM messages WHERE chat = ? AND id = ?", chat, message)
        return self.decode(found[0]) if found else None

    @staticmethod
    def decode(m):
        return {**m, "images": json.loads(m["images"]), "stats": json.loads(m["stats"])}

    def branch(self, chat, head):
        """The messages from the first one to `head`. `versions` are the ids of a message and its other versions."""
        every = {m["id"]: self.decode(m) for m in self.rows("SELECT * FROM messages WHERE chat = ? ORDER BY id", chat)}
        after = {}
        for m in every.values():
            after.setdefault(m["parent"], []).append(m["id"])
        out = []
        while head in every:
            out.append({**every[head], "versions": after[every[head]["parent"]]})
            head = every[head]["parent"]
        return out[::-1]

    def show_version(self, chat, message):
        """Show another version of a message, with the newest messages after it."""
        with self.lock:
            while True:
                after = self.rows("SELECT id FROM messages WHERE chat = ? AND parent = ? ORDER BY id DESC LIMIT 1", chat, message)
                if not after:
                    return self.change(chat, head=message)
                message = after[0]["id"]

    # ---- images and settings

    def add_image(self, chat, mime, data):
        image = uuid.uuid4().hex
        self.run("INSERT INTO images VALUES (?,?,?,?)", image, chat, mime, data)
        return image

    def image(self, image):
        found = self.rows("SELECT mime, data FROM images WHERE id = ?", image)
        return (found[0]["mime"], found[0]["data"]) if found else None

    def defaults(self):
        """The options of a new chat."""
        found = self.rows("SELECT value FROM settings WHERE key = 'defaults'")
        return json.loads(found[0]["value"]) if found else {}

    def set_defaults(self, options):
        self.run("INSERT OR REPLACE INTO settings VALUES ('defaults', ?)", json.dumps(options))

    # ---- the daily copy

    def copy_to(self, target):
        os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
        part = target + ".part"
        if os.path.exists(part):
            os.remove(part)
        self.run("VACUUM INTO ?", part)
        os.chmod(part, 0o600)
        os.rename(part, target)
        return target

    def backup(self, keep=14):
        """Write today's copy if it is missing. Keep the newest `keep` copies."""
        folder = os.path.join(self.folder, "backups")
        os.makedirs(folder, mode=0o700, exist_ok=True)
        target = os.path.join(folder, f"chats-{datetime.date.today()}.db")
        if not os.path.exists(target):
            self.copy_to(target)
        copies = sorted(n for n in os.listdir(folder) if re.fullmatch(r"chats-\d{4}-\d\d-\d\d\.db", n))
        for name in copies[:-keep]:
            os.remove(os.path.join(folder, name))
        return target
