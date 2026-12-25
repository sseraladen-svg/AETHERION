"""Goals of its own: break a mission into steps, and invent practice tasks at the edge of its ability."""
from __future__ import annotations

import tempfile
from pathlib import Path

from .selfmodel import CATEGORIES
from .tasks import Task

SPLIT = ('Break this mission into at most 6 concrete goals, in order, each checkable. Reply with JSON only: '
         '{"goals": ["..."]}')
INVENT = ('Invent ONE new practice task for a software agent in category "%s" at difficulty %d of 10. It must be '
          'unlike these earlier ones: %s. Reply with JSON only: {"name": "snake_case", "prompt": "the task", '
          '"files": {"name": "content"}, "check": "python code run in the task folder that fails with an '
          'assertion unless the task is done", "solution": {"name": "content of files that solve it"}}')


def _files(value):
    ok = isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) and k and ".." not in k
                                         and not Path(k).is_absolute() and ":" not in k for k, v in value.items())
    return value if ok else None


class Goals:
    def __init__(self, memory):
        self.db = memory.db
        self.memory = memory
        self.db.execute("CREATE TABLE IF NOT EXISTS goals (id INTEGER PRIMARY KEY, mission TEXT, text TEXT, "
                        "status TEXT DEFAULT 'open', report TEXT DEFAULT '')")
        self.db.commit()

    def add(self, text, mission=""):
        self.db.execute("INSERT INTO goals (mission, text) VALUES (?, ?)", (mission or text, text))
        self.db.commit()

    def add_mission(self, mission, ask_model):
        found = ask_model(SPLIT, mission).get("goals")
        steps = [s for s in found if isinstance(s, str) and s.strip()][:6] if isinstance(found, list) else []
        for step in steps or [mission]:
            self.add(step, mission)
        return steps or [mission]

    def next(self):
        row = self.db.execute("SELECT id, mission, text FROM goals WHERE status='open' ORDER BY id LIMIT 1").fetchone()
        return dict(zip(("id", "mission", "text"), row)) if row else None

    def finish(self, goal_id, status, report):
        self.db.execute("UPDATE goals SET status=?, report=? WHERE id=?", (status, report[:4000], goal_id))
        self.db.commit()

    def all(self):
        return [dict(zip(("id", "status", "text", "report"), r)) for r in
                self.db.execute("SELECT id, status, text, report FROM goals ORDER BY id")]

    # --- curiosity --------------------------------------------------------
    def choose(self):
        """The category where results are changing most, or that has been tried least."""
        history = {c: [] for c in CATEGORIES[:4]}  # only categories a script can check
        for row in self.memory.all("practice"):
            history.setdefault(row["key"], []).append(row["data"]["passed"])

        def interest(c):
            h = history[c][-10:]
            change = abs(sum(h[-5:]) / len(h[-5:]) - sum(h[:5]) / len(h[:5])) if len(h) >= 10 else 0.5
            return change + 1 / (len(history[c]) + 1) ** 0.5

        category = max(history, key=interest)
        level = 3
        for passed in history[category]:
            level = min(10, level + 1) if passed else max(1, level - 1)
        return category, level

    def invent(self, ask_model, can_run):
        """A task is accepted only if its check fails at the start and passes with its own solution."""
        if not can_run:
            return None
        category, level = self.choose()
        seen = [r["text"][:60] for r in self.memory.all("practice")][-15:]
        data = ask_model(INVENT % (category, level, seen), "Invent the task now.")
        files, solution = _files(data.get("files", {})), _files(data.get("solution", {}))
        if files is None or not solution or not all(isinstance(data.get(k), str) and data[k]
                                                    for k in ("name", "prompt", "check")):
            return None
        task = Task(data["name"][:40], data["prompt"], files, data["check"], solution)
        try:
            with tempfile.TemporaryDirectory() as folder:
                task.setup(folder)
                if task.verify(folder):
                    return None
                Task("", "", solution, "", {}).setup(folder)
                if not task.verify(folder):
                    return None
        except OSError:
            return None
        return category, level, task

    def record(self, category, level, task, passed):
        self.memory.add("practice", category, task.prompt, {"level": level, "passed": bool(passed)})
