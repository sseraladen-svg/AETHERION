"""World model: the agent says what it expects before acting, and is scored on what really happens."""
from __future__ import annotations


def head(command):
    parts = command.split()
    return " ".join(parts[:3] if parts[:2] == ["python", "-m"] else parts[:1])


class WorldModel:
    def __init__(self, memory):
        self.memory = memory

    def observe(self, command, expected, succeeded):
        expected = expected.strip().lower()
        right = None if expected not in ("success", "failure") else (expected == "success") == succeeded
        self.memory.add("prediction", head(command), command[:200], {"right": right, "succeeded": succeeded})
        return right

    def accuracy(self):
        marks = [p["data"]["right"] for p in self.memory.all("prediction") if p["data"]["right"] is not None]
        return (sum(marks) / len(marks) if marks else None), len(marks)

    def forecast(self, command):
        seen = [p["data"]["succeeded"] for p in self.memory.all("prediction") if p["key"] == head(command)][-30:]
        if len(seen) < 3:
            return None
        return f"'{head(command)}' succeeded {sum(seen)} of the last {len(seen)} times here"

    def describe(self):
        rows = {}
        for p in self.memory.all("prediction")[-200:]:
            rows.setdefault(p["key"], []).append(p["data"]["succeeded"])
        common = sorted(rows.items(), key=lambda kv: -len(kv[1]))[:5]
        return "; ".join(f"{k}: {sum(v)}/{len(v)} succeeded" for k, v in common)
