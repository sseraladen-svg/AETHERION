"""The cognitive cycle: assess, recall, act, check, reflect, remember."""
from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from dataclasses import dataclass, field

from .llm import ModelError
from .memory import Memory
from .selfmodel import CATEGORIES, SelfModel
from .skills import Skills
from .training import keep
from .world import WorldModel
from .tools import Tools
from .workspace import Workspace

PROMPTS = {
    "assess": "Classify the task and judge how likely you are to complete it correctly. Reply with JSON only: "
              '{"category": one of %s, "confidence": number from 0 to 1, "plan": "short plan", '
              '"unknowns": "what you do not know yet"}',
    "act": "You are the reasoning engine of an agent. Complete the task in the task folder using the tools. "
           "Look before you change things. Test your work by running it. Do not claim success you have not seen. "
           "When finished, say what you did and how you checked it.",
    "review": "You are a strict reviewer who did not do the work. Using the task, the report and the files, "
              'decide whether the task is really done. Reply with JSON only: {"ok": true or false, '
              '"problem": "what is wrong, or empty"}',
    "reflect": "From this run, write at most one short lesson that would help on a DIFFERENT future task. "
               'Reply with JSON only: {"lesson": "text, or empty", "topic": "few words"}',
}


def read_json(text):
    """The first JSON object in a reply, or {} if there is none."""
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {}


@dataclass
class Outcome:
    task: str
    report: str = ""
    category: str = "other"
    confidence: float = 0.5
    reviewed: bool | None = None
    verified: bool | None = None
    steps: int = 0
    log: list = field(default_factory=list)
    stopped: bool = False
    files: str = ""
    stated: float | None = None
    trace: tuple | None = None


class Agent:
    def __init__(self, model, config, prompts=None, ask=input, say=lambda text: None):
        self.model = model
        self.config = config.agent
        self.prompts = {**PROMPTS, **(prompts or {})}
        self.memory = Memory(self.config.data)
        self.self_model = SelfModel(self.memory)
        self.world = WorldModel(self.memory)
        self.skills = Skills(self.memory, self.config)
        self.ask = ask
        self.say = say
        self._trace = None

    def _one(self, system, user):
        reply = self.model.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return reply["content"]

    def ask_json(self, system, user):
        return read_json(self._one(system, user))

    def _perceive(self, task):
        c, space = self.config, Workspace(self.config.context_chars)
        space.post("environment", f"Operating system: {platform.system()}. Commands run in the task folder.", 0.9)
        if c.use_memory:
            for item in self.memory.search("lesson", task):
                space.post("lesson", item["text"], 0.8)
            for item in self.memory.search("episode", task, 2):
                space.post("past task", item["text"], 0.5)
        if c.predict and self.world.describe():
            space.post("world model", self.world.describe(), 0.6)
        if c.use_skills:
            for item in self.memory.search("skill", task):
                space.post("skill", f"{item['key']}: {item['text']}\n{item['data']['code']}", 0.7)
        return space

    def _act(self, task, space, tools, outcome):
        system = self.prompts["act"]
        specs = tools.specs()
        if self.model.tool_mode == "text":
            from .llm import TEXT_PROTOCOL
            system += "\n\n" + TEXT_PROTOCOL + json.dumps(specs)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"TASK:\n{task}\n\nWORKSPACE:\n{space.broadcast()}"}]
        outcome.stopped = False
        self._trace = (messages, specs)
        for _ in range(self.config.max_steps):
            reply = self.model.chat(messages, specs)
            messages.append(reply["message"])
            outcome.steps += 1
            if not reply["calls"]:
                return reply["content"]
            for call in reply["calls"]:
                self.say(f"  step {outcome.steps}: {call['name']}")
                result = tools.run(call["name"], call["args"])
                if self.model.tool_mode == "text":
                    messages.append({"role": "user", "content": f"TOOL RESULT ({call['name']}):\n{result}"})
                else:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        outcome.stopped = True
        return "Stopped: step limit reached before the task was finished."

    def run(self, task, folder=".", check=None, goal=None, remember=True):
        """check: optional function(folder) -> bool that decides success without trusting the model."""
        c = self.config
        outcome = Outcome(goal or task)
        tools = Tools(folder, self.memory, c, self.ask, self.world)
        space = self._perceive(task)
        had_skills = (Path(folder) / "skills").exists()
        if c.use_skills and not had_skills:
            for item in self.skills.install(task, folder):
                space.post("skill file", f"skills/{item['key']}.py is ready to import: {item['text']}", 0.75)
        if c.use_self_model:
            guess = read_json(self._one(self.prompts["assess"] % list(CATEGORIES),
                                        f"TASK:\n{task}\n\n{space.broadcast()}"))
            outcome.category = guess.get("category") if guess.get("category") in CATEGORIES else "other"
            stated = guess.get("confidence")
            stated = float(stated) if isinstance(stated, (int, float)) else None
            outcome.confidence = self.self_model.adjust(outcome.category, stated)
            space.post("self-model", self.self_model.describe(outcome.category), 1.0)
            space.post("plan", str(guess.get("plan", "")), 0.95)
            space.post("unknowns", str(guess.get("unknowns", "")), 0.85)
        else:
            stated = None
        for attempt in range(c.attempts):
            outcome.report = self._act(task, space, tools, outcome)
            if not c.review:
                break
            verdict = read_json(self._one(self.prompts["review"],
                                          f"TASK:\n{task}\n\nREPORT:\n{outcome.report}\n\nFILES:\n"
                                          f"{self._evidence(tools)}"))
            outcome.reviewed = verdict.get("ok") if isinstance(verdict.get("ok"), bool) else None
            if outcome.reviewed is not False:
                break
            self.say(f"  reviewer: {verdict.get('problem', '')}")
            space.post("reviewer", f"The last attempt was rejected: {verdict.get('problem', '')}", 1.0)
        outcome.files = self._evidence(tools)[:6000]
        if c.use_skills and not had_skills:
            self.skills.remove(folder)
        outcome.log = tools.log
        outcome.stated, outcome.trace = stated, self._trace
        outcome.verified = check(folder) if check else None
        if remember:
            self.remember(outcome)
        return outcome

    def remember(self, outcome):
        if outcome.verified and outcome.trace:
            keep(self.config.data, *outcome.trace)
        try:
            self._remember(outcome, outcome.stated)
        except ModelError as error:  # the work is done; never lose it because the lesson call failed
            self.say(f"  could not write a lesson: {error}")

    def _evidence(self, tools):
        parts, left = [], 12000
        for name in tools.list_files().splitlines()[:30]:
            try:
                text = tools.read_file(name)
            except (OSError, ValueError):
                continue
            parts.append(f"--- {name}\n{text[:min(left, 4000)]}")
            left -= len(parts[-1])
            if left <= 0:
                break
        return "\n".join(parts) or "(no files)"

    def _remember(self, outcome, stated):
        c = self.config
        self.self_model.record(outcome.category, stated, outcome.verified, outcome.steps)
        truth = {True: "passed its check", False: "failed its check", None: "was not independently checked"}
        if c.use_memory:
            self.memory.add("episode", outcome.category,
                            f"Task: {outcome.task[:200]} | It {truth[outcome.verified]}. "
                            f"Report: {outcome.report[:200]}")
            note = read_json(self._one(self.prompts["reflect"],
                                       f"TASK:\n{outcome.task}\nRESULT: it {truth[outcome.verified]}\n"
                                       f"ACTIONS:\n{json.dumps(outcome.log)[-4000:]}\nREPORT:\n{outcome.report[:1000]}"))
            if note.get("lesson"):
                lesson = str(note["lesson"])[:300]
                self.memory.add("lesson", str(note.get("topic") or lesson)[:60], lesson)
