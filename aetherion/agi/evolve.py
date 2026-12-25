"""Self-improvement, two ways. Both keep a change only if it measures better, and neither edits the live code.

1. evolve: the model rewrites its own working instructions; kept if tuning AND held-out scores improve.
2. improve_code: the agent edits a COPY of its source; you get a patch file to review.
"""
from __future__ import annotations

import copy
import difflib
import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from . import bench
from .agent import Agent, PROMPTS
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


def improve_code(model, config, goal, say=print):
    source = Path(__file__).resolve().parent
    out = Path(config.agent.data).resolve() / "proposed_change.patch"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        copy_at = Path(work) / "aetherion" / "agi"
        shutil.copytree(source, copy_at, ignore=shutil.ignore_patterns("__pycache__"))
        (copy_at.parent / "__init__.py").write_text("", encoding="utf-8")
        settings = copy.deepcopy(config)
        settings.agent = replace(config.agent, data=str(Path(work) / "scratch"))
        Agent(model, settings, say=say).run(
            f"This folder holds your own source code in aetherion/agi. Improve it: {goal}", work)
        broken = []
        for path in sorted(copy_at.rglob("*.py")):  # compile only: the changed code is never run here
            try:
                compile(path.read_text(encoding="utf-8"), path.name, "exec")
            except (SyntaxError, ValueError) as error:
                broken.append(f"{path.name}: {error}")
        diff = []
        for new in sorted(copy_at.rglob("*.py")):
            old = source / new.relative_to(copy_at)
            before = old.read_text(encoding="utf-8").splitlines() if old.exists() else []
            diff += difflib.unified_diff([line + "\n" for line in before],
                                         [line + "\n" for line in new.read_text(encoding="utf-8").splitlines()],
                                         f"a/aetherion/agi/{new.name}", f"b/aetherion/agi/{new.name}")
    out.write_text("".join(diff), encoding="utf-8", newline="\n")
    say(f"{'The changed files have valid syntax.' if not broken else 'WARNING: syntax errors in ' + '; '.join(broken)}\n"
        f"Patch ({len(diff)} lines) saved to {out}. Read it, then apply it yourself with: git apply \"{out}\"")
    return out
