"""What the system knows about itself, built only from checked outcomes."""
from __future__ import annotations

CATEGORIES = ("code", "debug", "math", "data", "writing", "research", "planning", "other")


class SelfModel:
    def __init__(self, memory):
        self.memory = memory

    def record(self, category, confidence, verified, steps):
        self.memory.add("outcome", category, "", {"confidence": confidence, "verified": verified, "steps": steps})

    def stats(self, category=None):
        rows = [o["data"] for o in self.memory.all("outcome") if category in (None, o["key"])]
        checked = [r for r in rows if r["verified"] is not None]
        rate = (sum(r["verified"] for r in checked) + 1) / (len(checked) + 2)
        said = [r for r in checked if r["confidence"] is not None]
        gap = sum(r["confidence"] - r["verified"] for r in said) / len(said) if said else 0.0
        return {"tried": len(rows), "checked": len(checked), "success_rate": rate, "overconfidence": gap}

    def adjust(self, category, stated):
        """Correct the model's stated confidence by how wrong it has been before."""
        s = self.stats(category)
        if stated is None:
            return s["success_rate"]
        weight = s["checked"] / (s["checked"] + 5)
        return min(1.0, max(0.0, stated - weight * s["overconfidence"]))

    def describe(self, category):
        s = self.stats(category)
        if not s["checked"]:
            return f"No checked record yet for {category} tasks."
        return (f"{category} tasks: {s['checked']} checked, about {s['success_rate']:.0%} passed. "
                f"Stated confidence has been {s['overconfidence']:+.0%} against reality.")
