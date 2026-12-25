"""Keeps verified successful runs as fine-tuning data, so the model itself can be improved on your server."""
from __future__ import annotations

import json
from pathlib import Path


def keep(folder, messages, tools):
    Path(folder).mkdir(parents=True, exist_ok=True)
    with (Path(folder) / "training.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"messages": messages, "tools": tools}) + "\n")
