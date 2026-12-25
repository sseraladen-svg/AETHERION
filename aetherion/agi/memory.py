"""Long-term memory in one SQLite file: what happened, what was learned, and reusable code."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path


def words(text):
    return {w for w in re.findall(r"[a-z0-9_]{3,}", text.lower())} - {"the", "and", "for", "with", "that", "this"}


class Memory:
    def __init__(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(Path(folder) / "memory.db", timeout=30)  # the dashboard reads it too
        self.db.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, kind TEXT, key TEXT, "
                        "text TEXT, data TEXT, created REAL, used INTEGER DEFAULT 0)")

    def add(self, kind, key, text, data=None):
        if kind in ("skill", "lesson"):
            self.db.execute("DELETE FROM items WHERE kind=? AND key=?", (kind, key))
        cursor = self.db.execute("INSERT INTO items (kind, key, text, data, created) VALUES (?,?,?,?,?)",
                                 (kind, key, text, json.dumps(data or {}), time.time()))
        self.db.commit()
        return cursor.lastrowid

    def search(self, kind, query, limit=3):
        """Items sharing the most words with the query. Simple on purpose; swap in embeddings here."""
        wanted, scored = words(query), []
        for row in self.db.execute("SELECT id, key, text, data FROM items WHERE kind=?", (kind,)):
            have = words(row[1] + " " + row[2])
            overlap = len(wanted & have)
            if overlap:
                scored.append((overlap / (len(wanted | have) ** 0.5), row[0], row))
        found = sorted(scored, reverse=True)[:limit]
        for _, item, _row in found:
            self.db.execute("UPDATE items SET used = used + 1 WHERE id=?", (item,))
        self.db.commit()
        return [{"key": r[1], "text": r[2], "data": json.loads(r[3])} for _, _, r in found]

    def all(self, kind):
        return [{"key": k, "text": t, "data": json.loads(d)} for k, t, d in
                self.db.execute("SELECT key, text, data FROM items WHERE kind=? ORDER BY id", (kind,))]
