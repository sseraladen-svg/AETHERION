"""Self-improving code, generation by generation. The parent process decides every score.

A candidate is a copy of the source with the agent's patch. It solves each task in a child process; this
(unchanged) process then runs the hidden check. Protected files may not change. Nothing is applied to the
live code until you run `promote`.
"""
from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from .agent import Agent
from .tasks import TASKS
from .tools import clean_env

PROTECTED = {"tools.py", "web.py", "tasks.py", "bench.py", "config.py", "cli.py", "generations.py", "live.py",
             "__main__.py", "__init__.py"}
SOURCE = Path(__file__).resolve().parent


def toml(config):
    def value(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(k)} = {value(x)}" for k, x in v.items()) + " }"
        return json.dumps(v)

    return "".join(f"[{section}]\n" + "".join(f"{k} = {value(v)}\n" for k, v in asdict(part).items())
                   for section, part in (("model", config.model), ("agent", config.agent)))


def score(package_root, config, tasks, say):
    """Run a version of the code on the tasks; the checks run here, not in that version."""
    passed = 0
    for task in tasks:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "task"
            folder.mkdir()
            task.setup(folder)
            settings = json.loads(json.dumps(asdict(config.agent)))
            settings.update(approval="auto", data=str(Path(temp) / "data"))
            from .config import Agent as AgentSettings
            from .config import Config
            file = Path(temp) / "c.toml"
            file.write_text(toml(Config(config.model, AgentSettings(**settings))), encoding="utf-8")
            env = {**clean_env(), "PYTHONPATH": str(package_root)}
            if config.model.api_key:
                env[config.model.api_key_env] = config.model.api_key
            try:
                subprocess.run([sys.executable, "-m", "aetherion.agi", "--config", str(file), "run", task.prompt,
                                "--folder", str(folder)], cwd=temp, env=env, capture_output=True,
                               stdin=subprocess.DEVNULL, timeout=900)
            except subprocess.TimeoutExpired:
                pass
            ok = task.verify(folder)
            passed += ok
            say(f"    {task.name}: {'pass' if ok else 'fail'}")
    return passed / len(tasks)


def make_candidate(root):
    target = Path(root) / "aetherion" / "agi"
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns("__pycache__"))
    (target.parent / "__init__.py").write_text("", encoding="utf-8")
    return target


def patch_of(candidate, baseline=SOURCE):
    """(patch text, names of changed files). New and deleted files are listed."""
    diff, changed = [], []
    for new in sorted(candidate.rglob("*.py")):
        name = new.relative_to(candidate).as_posix()
        old = baseline / name
        before = old.read_text(encoding="utf-8").splitlines() if old.exists() else []
        after = new.read_text(encoding="utf-8", errors="replace").splitlines()
        if before != after:
            changed.append(name)
            diff += difflib.unified_diff([x + "\n" for x in before], [x + "\n" for x in after],
                                         f"a/aetherion/agi/{name}" if old.exists() else "/dev/null",
                                         f"b/aetherion/agi/{name}")
    changed += [p.relative_to(baseline).as_posix() for p in baseline.rglob("*.py")
                if not (candidate / p.relative_to(baseline)).exists()]
    return "".join(diff), changed


def evolve_code(model, config, goal, generations=1, tasks=TASKS, say=print):
    store = Path(config.agent.data).resolve() / "generations"
    store.mkdir(parents=True, exist_ok=True)
    say("scoring the current code")
    base = score(SOURCE.parents[1], config, tasks, say)
    say(f"current code: {base:.0%}")
    kept = []
    for number in range(1, generations + 1):
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as seen:
            candidate = make_candidate(work)
            (candidate / "tasks.py").write_text("TASKS = []  # hidden while you improve the code\n", encoding="utf-8")
            baseline = Path(seen) / "agi"
            shutil.copytree(candidate, baseline)
            worker = Agent(model, config, say=say)
            worker.run(f"This folder holds your own source code in aetherion/agi. Make one focused improvement: {goal}. "
                       f"Do not change these files: {sorted(PROTECTED)}. Change only .py files in aetherion/agi.", work)
            worker.memory.db.close()
            patch, changed = patch_of(candidate, baseline)
            forbidden = sorted(PROTECTED & set(changed))
            if not changed or forbidden:
                say(f"generation {number}: rejected ("
                    f"{'touched protected files: ' + ', '.join(forbidden) if forbidden else 'no change'})")
                continue
            # score a clean copy holding only the changes that are in the patch
            with tempfile.TemporaryDirectory() as clean:
                target = make_candidate(clean)
                for name in changed:
                    if (candidate / name).exists():
                        (target / name).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(candidate / name, target / name)
                    else:
                        (target / name).unlink()
                trial = score(Path(clean), config, tasks, say)
        if trial > base:
            index = 1 + len(list(store.glob("*.patch")))
            path = store / f"{index:03d}.patch"
            path.write_text(patch, encoding="utf-8", newline="\n")
            kept.append(path)
            say(f"generation {number}: {trial:.0%} beats {base:.0%}. Read {path}, then apply it with: "
                f"python -m aetherion.agi promote {index}")
        else:
            say(f"generation {number}: {trial:.0%} does not beat {base:.0%}")
    return kept


def promote(config, number):
    """Apply a reviewed patch to the live code. Git can undo it."""
    path = Path(config.agent.data).resolve() / "generations" / f"{number:03d}.patch"
    root = SOURCE.parents[1]
    done = subprocess.run(["git", "apply", str(path)], cwd=root, capture_output=True, text=True,
                          env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)})
    return done.returncode == 0, done.stderr.strip()
