"""The model rewrites its own working instructions; kept only if tuning AND held-out scores improve.

Changes to the code itself are in generations.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import bench
from .agent import PROMPTS
from .tasks import TASKS


def evolve(model, config, rounds=3, say=print):
    folder = Path(config.agent.data)
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "prompts.json"
    best = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    tune, held = TASKS[0::2], TASKS[1::2]
    current = bench.run(model, config, tune, prompts=best)
    held_score = bench.score(bench.run(model, config, held, prompts=best))
    for number in range(1, rounds + 1):
        failed = [r["task"] for r in current if not r["passed"]]
        reply = model.chat([{"role": "system", "content":
                             "Improve the working instructions of an agent. Reply with the new instructions only. "
                             "They must be general: never mention particular tasks, files or answers."},
                            {"role": "user", "content": f"Current instructions:\n{best.get('act', PROMPTS['act'])}\n\n"
                             f"Failed: {len(failed)} of {len(tune)} tasks."}])
        candidate = {**best, "act": reply["content"].strip()[:2000]}
        trial = bench.run(model, config, tune, prompts=candidate)
        verdict = "rejected"
        if candidate["act"] and bench.score(trial) > bench.score(current):
            trial_held = bench.score(bench.run(model, config, held, prompts=candidate))
            if trial_held >= held_score:
                best, current, held_score, verdict = candidate, trial, trial_held, "kept"
                saved.write_text(json.dumps(best, indent=1), encoding="utf-8")
        say(f"round {number}: tuning {bench.score(trial):.0%}, {verdict}")
    return best
