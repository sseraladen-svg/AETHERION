"""Core: persistent memory, safe tools, planner, task agent, agent message board."""
from __future__ import annotations

import ast
import json
import math
import operator
import sqlite3
from collections import deque

KINDS = ("working", "episodic", "semantic", "procedural")


class Memory:
    """SQLite store. Working memory is a small in-process buffer; the rest persists."""

    def __init__(self, path: str = ":memory:", working_size: int = 7):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memory("
            "id INTEGER PRIMARY KEY, kind TEXT, key TEXT, value TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS memory_key ON memory(kind, key)")
        self.working: deque = deque(maxlen=working_size)

    def add(self, kind: str, key: str, value) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown memory kind: {kind}")
        if kind == "working":
            self.working.append((key, value))
            return
        with self.db:
            if kind in ("semantic", "procedural"):  # facts and skills are updated
                self.db.execute("DELETE FROM memory WHERE kind=? AND key=?", (kind, key))
            self.db.execute(
                "INSERT INTO memory(kind,key,value) VALUES(?,?,?)",
                (kind, key, json.dumps(value)),
            )

    def recall(self, kind: str, key: str):
        """Newest value for key, or None."""
        if kind == "working":
            return next((v for k, v in reversed(self.working) if k == key), None)
        row = self.db.execute(
            "SELECT value FROM memory WHERE kind=? AND key=? ORDER BY id DESC LIMIT 1",
            (kind, key),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def count(self, kind: str) -> int:
        if kind == "working":
            return len(self.working)
        return self.db.execute("SELECT COUNT(*) FROM memory WHERE kind=?", (kind,)).fetchone()[0]


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def calculate(expr: str) -> float:
    """Arithmetic only. Walks the syntax tree, so no code can be executed."""

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only basic arithmetic is allowed")

    if len(expr) > 200:
        raise ValueError("expression too long")
    try:
        result = walk(ast.parse(expr, mode="eval").body)
        finite = math.isfinite(result)
    except (SyntaxError, ArithmeticError) as error:
        raise ValueError(f"cannot calculate: {error}") from error
    if not finite:
        raise ValueError("result is not a finite number")
    return result


def plan(goal: str, actions: dict, start: frozenset) -> list[str] | None:
    """Breadth-first search. actions = {name: (needs, adds)}. Returns a shortest plan."""
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        state, steps = queue.popleft()
        if goal in state:
            return steps
        for name, (needs, adds) in actions.items():
            if set(needs) <= state:
                nxt = state | frozenset(adds)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, steps + [name]))
    return None


class Agent:
    """Runs a task: recall a known answer, otherwise use a tool, then remember."""

    def __init__(self, memory: Memory):
        self.memory = memory
        self.tools = {"calc": calculate}

    def run(self, tool: str, arg: str) -> dict:
        key = f"{tool}:{arg}"
        known = self.memory.recall("semantic", key)
        if known is not None:
            return {"ok": True, "result": known, "source": "memory"}
        try:
            result = self.tools[tool](arg)
        except Exception as error:  # a failed task is recorded, never hidden
            self.memory.add("episodic", key, {"ok": False, "error": repr(error)})
            return {"ok": False, "error": repr(error), "source": "tool"}
        self.memory.add("semantic", key, result)
        self.memory.add("episodic", key, {"ok": True, "result": result})
        return {"ok": True, "result": result, "source": "tool"}


class Board:
    """Shared message board. A claim is accepted only after another role reviews it."""

    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS claims(id INTEGER PRIMARY KEY, data TEXT)")
        self.claims: list[dict] = [
            json.loads(row[0]) for row in self.db.execute("SELECT data FROM claims ORDER BY id")
        ]

    def _save(self, claim_id: int) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO claims VALUES(?,?)",
                            (claim_id, json.dumps(self.claims[claim_id])))

    def post(self, author: str, claim: str, evidence: dict) -> int:
        self.claims.append({"author": author, "claim": claim, "evidence": evidence, "reviews": []})
        self._save(len(self.claims) - 1)
        return len(self.claims) - 1

    def review(self, claim_id: int, reviewer: str, passed: bool, reason: str) -> None:
        if claim_id < 0:
            raise ValueError("unknown claim")
        claim = self.claims[claim_id]
        if any(r["reviewer"] == reviewer for r in claim["reviews"]):
            raise ValueError("already reviewed by this role")
        if reviewer == claim["author"]:
            raise ValueError("authors cannot review their own claim")
        claim["reviews"].append({"reviewer": reviewer, "passed": passed, "reason": reason})
        self._save(claim_id)

    def status(self, claim_id: int) -> str:
        reviews = self.claims[claim_id]["reviews"]
        if not reviews:
            return "unreviewed"
        return "accepted" if all(r["passed"] for r in reviews) else "rejected"
