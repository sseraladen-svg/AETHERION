"""The shared workspace: every part posts here, and only the most important items reach the model."""
from __future__ import annotations


class Workspace:
    def __init__(self, budget=6000):
        self.budget = budget
        self.items = []

    def post(self, source, text, salience):
        if text and not any(i["text"] == text for i in self.items):
            self.items.append({"source": source, "text": text, "salience": salience})

    def broadcast(self):
        chosen, used = [], 0
        for item in sorted(self.items, key=lambda i: -i["salience"]):
            block = f"[{item['source']}] {item['text']}"
            if used + len(block) <= self.budget:
                chosen.append(block)
                used += len(block)
        return "\n".join(chosen)
