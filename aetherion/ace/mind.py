"""The unified mind: workspace, self-model, confidence check, autobiography, skills and drives."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass

import numpy as np

from .brain import NAMES, Guide, features
from .dsl import B, I, L, OPS, X, expand, run, show, size, type_of, uses_input
from .mechanisms import enumerate_programs, numeric, random_programs, recall

MODULES = ("recall", "numeric", "guided", "skills", "synth")


@dataclass
class Config:
    """The architecture. Every experiment changes one or a few of these; evolution mutates them."""
    modules: tuple = MODULES
    budget: int = 4000           # candidate evaluations per task
    cycles: int = 1              # passes over the modules; a second pass repeats work (see experiment C8)
    broadcast: bool = True       # modules share partial programs through the workspace
    attention: str = "self"      # order modules by the self-model, or "fixed"
    allocation: str = "self"     # budget shares from the self-model, or "equal"
    learn_self: bool = True
    ignition: float = 0.6        # confidence needed to stop early
    agreement: bool = True       # use disagreement between matching programs as a doubt signal
    abstain: float = 0.0         # do not answer below this confidence
    second_look: bool = False    # spend more when unsure
    skill_limit: int = 24
    eviction: str = "useful"     # or "oldest"
    abstraction: bool = True     # invent new operations from repeated sub-programs
    guide_top: int = 14
    prune: bool = True
    search: str = "enumerate"    # or "random"
    replay: bool = False         # practise again where the self-model was surprised
    curiosity: bool = False      # choose practice tasks by learning progress


def logistic(w, x):
    return float(1 / (1 + np.exp(-np.clip(w @ x, -30, 30))))


class SelfModel:
    """Learns, from what actually happened, how likely each module is to solve a task."""

    def __init__(self, data=None):
        data = data or {}
        self.w = {m: np.array(data.get("w", {}).get(m, np.zeros(14))) for m in MODULES}
        self.tried = {m: data.get("tried", {}).get(m, 0) for m in MODULES}
        self.spent = {m: data.get("spent", {}).get(m, 1000.0) for m in MODULES}
        self.cost_w = np.array(data.get("cost_w", [0.3] + [0.0] * 13), float)  # predicts cost / budget

    @staticmethod
    def look(task, skills):
        f = features(task)
        return np.array([1, f[0], f[1], f[2], f[3], f[4], f[7], f[9], f[10], f[12], f[14], f[29],
                         min(skills, 40) / 40, f[18] + f[19]], float)

    def predict(self, module, x):
        return logistic(self.w[module], x)

    def learn(self, module, x, success, cost):
        self.w[module] += 0.15 * (success - self.predict(module, x)) * x
        self.tried[module] += 1
        self.spent[module] += 0.1 * (cost - self.spent[module])

    def data(self):
        return {"w": {m: self.w[m].tolist() for m in MODULES}, "tried": self.tried, "spent": self.spent,
                "cost_w": self.cost_w.tolist()}


class Metacognition:
    """Estimates whether an answer is right, from how it was reached. Learns from checked answers."""

    def __init__(self, weights=None):
        self.w = np.array(weights if weights is not None else [0.5, -0.3, 1.0, -0.3, 0, 0, 0, 0, 0, 0.5])

    @staticmethod
    def evidence(task, expr, matches, module, extra, agreement):
        chosen = [run(expr, x, extra) for x, _ in task["hidden"]]
        others = [[run(m, x, extra) for x, _ in task["hidden"]] for m in matches if m != expr]
        same = np.mean([np.mean([a == b for a, b in zip(chosen, o)]) for o in others]) if others else 1.0
        return np.array([1, size(expr) / 4, same if agreement else 1.0,
                         min(len(others), 7) / 7 if agreement else 0,
                         *[module == m for m in MODULES],
                         sum(v is not None for v in chosen) / len(chosen)], float)

    def confidence(self, x):
        return logistic(self.w, x)

    def learn(self, x, correct):
        self.w += 0.1 * (correct - self.confidence(x)) * x


class Mind:
    def __init__(self, config=None, guide=None, path=None, seed=0):
        self.config = config or Config()
        self.guide = guide
        self.rng = np.random.default_rng(seed)
        self.self_model = SelfModel()
        self.meta = Metacognition()
        self.memory = []   # programs that solved earlier tasks
        self.skills = {}   # learned operations: name -> (argument types, result type, program)
        self.uses = {}
        self.episodes = []
        self.born = 0
        self.path = path
        self.db = None
        if path:
            self.db = sqlite3.connect(path)
            self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, data TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS episodes (n INTEGER PRIMARY KEY, data TEXT)")
            self._load()

    # --- autobiography ---------------------------------------------------
    def state(self):
        return {"self": self.self_model.data(), "meta": self.meta.w.tolist(), "memory": self.memory,
                "skills": self.skills, "uses": self.uses, "born": self.born, "config": asdict(self.config)}

    def restore(self, data):
        def tup(v):
            return tuple(tup(a) for a in v) if isinstance(v, list) else v
        self.self_model = SelfModel(data["self"])
        self.meta = Metacognition(data["meta"])
        self.memory = [tup(e) for e in data["memory"]]
        self.skills = {k: tup(v) for k, v in data["skills"].items()}
        self.uses, self.born = data["uses"], data["born"]

    def _load(self):
        row = self.db.execute("SELECT data FROM state WHERE id=1").fetchone()
        if row:
            self.restore(json.loads(row[0]))
        self.episodes = [json.loads(r[0]) for r in self.db.execute("SELECT data FROM episodes ORDER BY n")]

    def save(self):
        if self.db:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(self.state()),))
            self.db.commit()

    # --- skills -----------------------------------------------------------
    def _add_skill(self, expr, in_type, out_type):
        flat = expand(expr, self.skills)
        if size(flat) < 3 or any(v[2] == flat for v in self.skills.values()):
            return
        self.born += 1
        name = f"skill_{self.born}"
        self.skills[name] = ((in_type,), out_type, flat)
        self.uses[name] = 0
        while len(self.skills) > self.config.skill_limit:
            old = list(self.skills)[:-1]
            victim = old[0] if self.config.eviction == "oldest" else min(old, key=lambda k: self.uses[k])
            del self.skills[victim], self.uses[victim]

    def _abstract(self):
        """A two-step chain seen in two different solutions becomes a new operation."""
        chains = {}
        for i, expr in enumerate(self.memory[-60:]):
            stack = [expr]
            while stack:
                e = stack.pop()
                if e[0] in ("x", "c"):
                    continue
                stack.extend(e[1:])
                if len(e) == 2 and e[0] in OPS and len(e[1]) == 2 and e[1][0] in OPS:
                    chains.setdefault((e[0], e[1][0]), set()).add(i)
        for (outer, inner), where in chains.items():
            if len(where) >= 2:
                self._add_skill((outer, (inner, X)), OPS[inner][0][0], OPS[outer][1])

    # --- one module -------------------------------------------------------
    def _run_module(self, name, task, budget, leaves):
        c = self.config
        if name == "recall":
            return recall(task, self.memory, self.skills, budget)
        if name == "numeric":
            return numeric(task, leaves, self.skills, budget)
        if c.search == "random":
            return random_programs(task, budget, NAMES, self.skills, self.rng)
        if name == "guided":
            if self.guide is None:
                return enumerate_programs(task, 0, [], self.skills)
            return enumerate_programs(task, budget, self.guide.top(task, c.guide_top), self.skills, leaves, c.prune)
        if name == "skills":
            if not self.skills:
                return enumerate_programs(task, 0, [], self.skills)
            ops = list(self.skills)[::-1] + NAMES
            return enumerate_programs(task, budget, ops, self.skills, leaves, c.prune)
        return enumerate_programs(task, budget, NAMES, self.skills, leaves, c.prune)

    # --- the workspace ----------------------------------------------------
    def think(self, task):
        """Modules compete for attention, post to the workspace, and a confident answer ends the search."""
        c = self.config
        x = SelfModel.look(task, len(self.skills))
        predicted = {m: self.self_model.predict(m, x) for m in c.modules}
        order = list(c.modules)
        if c.attention == "self":
            order.sort(key=lambda m: -predicted[m] / (self.self_model.spent[m] + 500))
        weight = {m: 1.0 for m in order}
        if c.allocation == "self":
            weight = {m: 0.3 + predicted[m] for m in order}
        total_weight = sum(weight.values())
        board, leaves, best, spent, trace = {}, [], None, 0, []
        budget = c.budget
        cycle = 0
        while cycle < c.cycles:
            for m in order:
                share = int(budget * weight[m] / total_weight / c.cycles)
                if cycle == c.cycles - 1 and m == order[-1]:
                    share = max(share, budget - spent)
                share = min(share, budget - spent)
                if share <= 0:
                    continue
                result = self._run_module(m, task, share, leaves if c.broadcast else [])
                spent += result.cost
                found = [e for e in result.matches if uses_input(e)]
                trace.append({"cycle": cycle + 1, "module": m, "cost": result.cost, "found": len(found)})
                for expr in found:
                    board.setdefault(expr, m)
                if c.broadcast:
                    for score, expr in result.partials:
                        if expr not in leaves and uses_input(expr) and size(expr) > 1:
                            leaves.append(expr)
                    leaves = leaves[-6:]
                for expr in found[:3]:
                    ev = Metacognition.evidence(task, expr, list(board), board[expr], self.skills, c.agreement)
                    conf = self.meta.confidence(ev)
                    if best is None or conf > best[0]:
                        best = (conf, expr, board[expr], ev)
                if best and best[0] >= c.ignition:
                    break
            if best and best[0] >= c.ignition:
                break
            cycle += 1
            if cycle == c.cycles and c.second_look and budget == c.budget and (best is None or best[0] < 0.5):
                budget, cycle = c.budget * 2, c.cycles - 1
        return best, spent, predicted, x, trace

    def solve(self, task, learn=True):
        c = self.config
        best, spent, predicted, x, trace = self.think(task)
        correct, conf, module, program = False, 0.0, None, None
        if best:
            conf, expr, module, evidence = best
            program = show(expand(expr, self.skills))
            correct = all(run(expr, i, self.skills) == o for i, o in task["hidden"])
        answered = best is not None and conf >= c.abstain
        predicted_cost = float(np.clip(self.self_model.cost_w @ x, 0, 2) * c.budget)
        episode = {"family": task["family"], "correct": bool(correct), "answered": answered,
                   "solved": bool(correct and answered), "confidence": conf, "module": module,
                   "predicted": float(max(predicted.values())) if predicted else 0.0,
                   "cost": spent, "predicted_cost": predicted_cost, "program": program, "trace": trace}
        if learn:
            if c.learn_self:
                self.self_model.cost_w += 0.05 * (spent / c.budget - self.self_model.cost_w @ x) * x / (x @ x)
                winners = {t["module"] for t in trace if t["found"]}
                for t in trace:
                    self.self_model.learn(t["module"], x, float(t["module"] in winners), t["cost"])
            if best:
                self.meta.learn(evidence, float(correct))
                if correct:
                    flat = expand(expr, self.skills)
                    for name in {t for t in self.skills if f"'{t}'" in repr(expr)}:
                        self.uses[name] += 1
                    if flat not in self.memory:
                        self.memory.append(flat)
                        self.memory = self.memory[-200:]
                    if "skills" in c.modules:
                        self._add_skill(expr, type_of(task["shown"][0][0]), type_of(task["shown"][0][1]))
                        if c.abstraction:
                            self._abstract()
        self.episodes.append(episode)
        if self.db:
            self.db.execute("INSERT INTO episodes (data) VALUES (?)", (json.dumps(episode),))
            self.save()
        return episode

    # --- drives -----------------------------------------------------------
    def practise(self, pool, count):
        """Practice on a pool of tasks. With curiosity, pick the family where results are changing most."""
        c = self.config
        history, done, surprised = {}, 0, []
        waiting = {}
        for task in pool:
            waiting.setdefault(task["family"], []).append(task)
        queue = list(pool)
        while done < count and (queue if not c.curiosity else any(waiting.values())):
            if c.curiosity:
                def interest(f):
                    h = history.get(f, [])
                    progress = abs(np.mean(h[-3:]) - np.mean(h[-6:-3])) if len(h) >= 6 else 0.5
                    return progress + 0.5 / np.sqrt(len(h) + 1)
                family = max((f for f in waiting if waiting[f]), key=interest)
                task = waiting[family].pop(0)
            else:
                task = queue.pop(0)
            e = self.solve(task)
            history.setdefault(task["family"], []).append(e["correct"])
            if abs(e["predicted"] - e["correct"]) > 0.5:
                surprised.append(task)
            done += 1
        if c.replay:
            for task in surprised:
                if not self.solve(task)["correct"]:
                    continue


__all__ = ["Config", "Mind", "Guide", "MODULES", "B", "I", "L"]
