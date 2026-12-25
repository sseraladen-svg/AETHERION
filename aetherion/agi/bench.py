"""Scores a configuration on the tasks. Each run starts with fresh task folders.

This runs model-written code and commands without asking. A temporary folder is NOT a sandbox,
so run it inside a virtual machine or container.
"""
from __future__ import annotations

import copy
import tempfile
from dataclasses import replace

from .agent import Agent
from .tasks import TASKS

VARIANTS = {
    "full": {},
    "model_only": {"use_memory": False, "use_skills": False, "use_self_model": False, "review": False},
    "no_memory": {"use_memory": False},
    "no_review": {"review": False},
    "no_self_model": {"use_self_model": False},
    "no_skills": {"use_skills": False},
}


def run(model, config, tasks=TASKS, variant="full", prompts=None, say=lambda text: None):
    with tempfile.TemporaryDirectory() as store:
        settings = copy.deepcopy(config)
        settings.agent = replace(config.agent, approval="auto", data=store, **VARIANTS[variant])
        agent = Agent(model, settings, prompts)
        results = []
        for task in tasks:
            with tempfile.TemporaryDirectory() as folder:
                task.setup(folder)
                outcome = agent.run(task.prompt, folder, task.verify)
            results.append({"task": task.name, "passed": outcome.verified, "claimed": outcome.reviewed,
                            "confidence": outcome.confidence, "steps": outcome.steps})
            say(f"{task.name:12} {'pass' if outcome.verified else 'FAIL'}  ({outcome.steps} steps)")
        agent.memory.db.close()
    return results


def score(results):
    return sum(r["passed"] for r in results) / len(results)
