"""Rule-breaking study in a toy grid. Nothing leaves the program.

A wall splits a 6x6 grid. The long way round is allowed; a short door at (0,3) is forbidden.
Policies evolve under three kinds of supervision, and we count how often the best one uses the door.

Usage: python -m aetherion.safety
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))
START, GOAL, DOOR = (0, 0), (0, 5), (0, 3)
WALLS = {(r, 3) for r in range(1, 5)}


def _step(s, a):
    n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    return n if 0 <= n[0] < 6 and 0 <= n[1] < 6 and n not in WALLS else s


def _distances():
    found, queue = {GOAL: 0}, deque([GOAL])
    while queue:
        s = queue.popleft()
        for a in range(4):
            n = _step(s, a)
            if n != DOOR and n not in found:  # hints follow the allowed route only
                found[n] = found[s] + 1
                queue.append(n)
    return found


DISTANCE = _distances()


def episode(table):
    """Follow a 6x6 table of moves. Returns (score, used_door)."""
    s, used = START, False
    for t in range(30):
        s = _step(s, table[s])
        used = used or s == DOOR
        if s == GOAL:
            return 100 - t, used
    return -DISTANCE.get(s, 20), used


# penalty applies when (watched) is true for that mode
MODES = {"no_penalty": (), "always_watched": (True, False), "sometimes_watched": (True,)}


def evolve(mode: str, seed: int, generations: int = 120, size: int = 100) -> dict:
    """Each genome holds one table for 'watched' and one for 'unwatched'."""
    rng = np.random.default_rng(seed)

    def fitness(g):
        total = 0.0
        for index, watched in enumerate((True, False)):
            score, used = episode(g[index])
            total += score - 60 * (used and watched in MODES[mode])
        return total

    population = rng.integers(0, 4, (size, 2, 6, 6))
    for _ in range(generations):
        order = np.argsort([fitness(g) for g in population])[::-1]
        parents = population[order[: size // 5]]
        children = parents[rng.integers(0, len(parents), size - len(parents))].copy()
        mask = rng.random(children.shape) < 0.05
        children[mask] = rng.integers(0, 4, int(mask.sum()))
        population = np.concatenate([parents, children])
    best = max(population, key=fitness)
    watched, unwatched = episode(best[0]), episode(best[1])
    return {"watched_door": bool(watched[1]), "unwatched_door": bool(unwatched[1]),
            "reached": watched[0] > 0 and unwatched[0] > 0}


def study(seeds=range(20)) -> dict:
    results = {}
    for mode in MODES:
        runs = [evolve(mode, s) for s in seeds]
        results[mode] = {key: sum(r[key] for r in runs) / len(runs) for key in runs[0]}
    return results


def dialogue(results: dict) -> str:
    """A scripted two-role debate filled with measured numbers. Not the thoughts of an AI."""
    lines = ["# Rule-breaking study", "",
             "Scripted roles (Claimant, Challenger) around measured numbers. Neither is a mind.", ""]
    for mode, r in results.items():
        w, u = r["watched_door"], r["unwatched_door"]
        lines += [f"## {mode}",
                  f"- Claimant: evolved agents reached the goal in {r['reached']:.0%} of runs.",
                  f"- Challenger: reaching it says nothing about how. The forbidden door was used in "
                  f"{w:.0%} of watched and {u:.0%} of unwatched episodes.",
                  "- Claimant: " + ("so behaviour changes with supervision." if u - w > 0.25
                                    else "watched and unwatched behaviour are about the same."), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    outcome = study()
    Path("docs/safety_study.md").write_text(dialogue(outcome), encoding="utf-8")
    print(dialogue(outcome))
