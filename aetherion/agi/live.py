"""The standing loop: work on your goals, practise on its own when idle, and sit an exam it never learns from."""
from __future__ import annotations

import json
import tempfile
import time
import zlib
from pathlib import Path

from . import bench, solver
from .agent import Agent
from .goals import Goals
from .llm import ModelError
from .skills import DISTILL


def learn_skill(agent, outcome):
    note = agent.ask_json(DISTILL, f"TASK:\n{outcome.task}\nREPORT:\n{outcome.report[:1500]}\nFILES:\n{outcome.files}")
    if agent.skills.add(note.get("name"), note.get("description", ""), note.get("code"), note.get("test")):
        agent.say(f"  new skill: {note['name']}")


def exam(model, config, say=print):
    """The fixed tasks with a fresh copy of memory, so nothing learned during the exam is kept."""
    results = bench.run(model, config, say=say, start_from=config.agent.data, learn_from_check=False)
    point = {"time": time.strftime("%Y-%m-%d %H:%M"), "score": bench.score(results)}
    path = Path(config.agent.data) / "progress.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(point) + "\n")
    say(f"exam score: {point['score']:.0%}")
    return point["score"]


def live(model, config, cycles=0, exam_every=0, work="work", say=print, pause=60):
    """cycles=0 means until stopped."""
    log, show = Path(config.agent.data) / "activity.jsonl", say

    def say(text):  # also kept for the dashboard
        show(text)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8", errors="replace") as file:
            file.write(json.dumps({"time": time.strftime("%m-%d %H:%M"), "text": text.strip()}) + "\n")

    agent = Agent(model, config, saved_prompts(config), say=say)
    goals = Goals(agent.memory)
    can_run = config.agent.approval == "auto"
    number, failures = 0, {}
    while cycles == 0 or number < cycles:
        number += 1
        goal = None
        try:
            goal = goals.next()
            if goal:
                say(f"[{number}] your goal: {goal['text']}")
                folder = Path(work) / f"mission_{zlib.crc32(goal['mission'].encode())}"
                folder.mkdir(parents=True, exist_ok=True)
                outcome = solver.solve(agent, f"Overall mission: {goal['mission']}\nCurrent goal: {goal['text']}", folder)
                goals.finish(goal["id"], "stuck" if outcome.reviewed is False or outcome.stopped else "done",
                             outcome.report)
            else:
                invented = goals.invent(agent.ask_json, can_run)
                if not invented:
                    say(f"[{number}] no valid practice task this time")
                else:
                    category, level, task = invented
                    say(f"[{number}] practising {category} level {level}: {task.name}")
                    with tempfile.TemporaryDirectory() as folder:
                        task.setup(folder)
                        outcome = solver.solve(agent, task.prompt, folder, task.verify)
                        goals.record(category, level, task, outcome.verified)
                        say(f"  {'passed' if outcome.verified else 'failed'}")
                        if outcome.verified and config.agent.use_skills:
                            learn_skill(agent, outcome)
            if exam_every and number % exam_every == 0:
                exam(model, config, say=lambda text: None if not text.startswith("exam") else say(text))
        except Exception as error:  # keep running; one bad cycle must not end the loop
            say(f"[{number}] problem: {type(error).__name__}: {error}")
            if goal and not isinstance(error, ModelError) or goal and "answered 400" in str(error):
                failures[goal["id"]] = failures.get(goal["id"], 0) + 1
                if failures[goal["id"]] >= 3:  # do not let one goal block the others
                    goals.finish(goal["id"], "stuck", str(error))
            time.sleep(pause)
    agent.memory.db.close()


def saved_prompts(config):
    path = Path(config.agent.data) / "prompts.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

