"""Unfamiliar problems: if the first approach is rejected, try other approaches from the original files.

The reviewer decides which attempt to keep. A benchmark's hidden check never does; it only records results.
"""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

STRATEGIES = (
    "",
    "First write a small test that shows what success means, watch it fail, then solve until it passes.",
    "Break the problem into small parts. Solve and check each part before joining them.",
    "Earlier approaches failed. State your assumptions, question the most doubtful one, and try a different method.",
)
def skipper(keep_out):
    """Leave out .git, caches and the agent's own data folder, even when it sits inside the task folder."""
    keep_out = Path(keep_out).resolve()

    def ignore(folder, names):
        return [n for n in names if n in (".git", "__pycache__") or (Path(folder) / n).resolve() == keep_out]

    return ignore


def copy(source, target, data, **options):
    shutil.copytree(source, target, ignore=skipper(data), ignore_dangling_symlinks=True, **options)


def mirror(source, target, data):
    """Make target's files match source, leaving .git and the data folder alone."""
    source, target, data = Path(source), Path(target), Path(data).resolve()
    for path in sorted(target.rglob("*"), reverse=True):
        relative = path.relative_to(target)
        full = path.parent.resolve() / path.name
        if ".git" in relative.parts or full == data or data in full.parents or (source / relative).exists():
            continue
        if path.is_dir() and not path.is_symlink():
            if not any(path.iterdir()):
                path.rmdir()
        else:
            path.unlink()
    copy(source, target, data, dirs_exist_ok=True)


def _attempts(agent, task, folder):
    """The first attempt the reviewer accepts, or else the first attempt. Nothing is graded or stored here."""
    tries = max(1, min(agent.config.strategies, len(STRATEGIES)))
    data = Path(agent.config.data).resolve()
    with tempfile.TemporaryDirectory() as temp:
        original = Path(temp) / "original"
        if tries > 1:
            copy(folder, original, data)
        outcome = agent.run(task, folder, remember=False)
        if outcome.reviewed is not False and not outcome.stopped:
            return outcome
        for number in range(1, tries):
            agent.say("  that approach was rejected; trying another")
            attempt = Path(temp) / f"attempt{number}"
            shutil.copytree(original, attempt)
            other = agent.run(f"{task}\n\nApproach: {STRATEGIES[number]}", attempt, goal=task, remember=False)
            if other.reviewed is not False and not other.stopped:
                copy(folder, data / "backups" / str(time.time_ns()), data)  # so nothing is lost for good
                mirror(attempt, folder, data)
                return other
    return outcome


def solve(agent, task, folder=".", check=None, learn_from_check=True):
    """Grade once, after the choice is made, so a grade can never steer which attempt is kept."""
    outcome = _attempts(agent, task, folder)
    passed = check(folder) if check else None
    outcome.verified = passed if learn_from_check else None
    agent.remember(outcome)
    outcome.verified = passed
    return outcome
