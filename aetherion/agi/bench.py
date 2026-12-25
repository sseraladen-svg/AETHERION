"""Scores a configuration on the tasks. Each run starts with fresh task folders.

This runs model-written code and commands without asking. A temporary folder is NOT a sandbox,
so run it inside a virtual machine or container.
"""
from __future__ import annotations

import copy
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from . import solver
from .agent import Agent
from .tasks import TASKS

VARIANTS = {
    "full": {},
    "model_only": {"use_memory": False, "use_skills": False, "use_self_model": False, "review": False,
                   "predict": False, "strategies": 1},
    "one_approach": {"strategies": 1},
    "no_world_model": {"predict": False},
    "no_memory": {"use_memory": False},
    "no_review": {"review": False},
    "no_self_model": {"use_self_model": False},
    "no_skills": {"use_skills": False},
}


def run(model, config, tasks=TASKS, variant="full", prompts=None, say=lambda text: None, start_from=None, learn_from_check=True):
    with tempfile.TemporaryDirectory() as store:
        settings = copy.deepcopy(config)
        settings.agent = replace(config.agent, approval="auto", data=store, **VARIANTS[variant])
        if start_from and (Path(start_from) / "memory.db").exists():
            shutil.copy(Path(start_from) / "memory.db", Path(store) / "memory.db")
        agent = Agent(model, settings, prompts)
        results = []
        for task in tasks:
            with tempfile.TemporaryDirectory() as folder:
                task.setup(folder)
                outcome = solver.solve(agent, task.prompt, folder, task.verify, learn_from_check)
            results.append({"task": task.name, "passed": outcome.verified, "claimed": outcome.reviewed,
                            "confidence": outcome.confidence, "steps": outcome.steps})
            say(f"{task.name:12} {'pass' if outcome.verified else 'FAIL'}  ({outcome.steps} steps)")
        agent.memory.db.close()
    return results


def score(results):
    return sum(r["passed"] for r in results) / len(results)
