"""Autonomous research loop that needs no API key.

Roles: proposer picks an untried setting, experimenter tests it, validator repeats the test on
unseen seeds. Finished trials are kept in memory, so a restart continues where it stopped.
If a local Ollama model is running it may choose which hypothesis goes first.

Usage: python -m aetherion.researcher [minutes]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from .core import Board, Memory
from .improve import compare

# name -> (function(params, seed), current setting, values to try)


def evolution_score(params, seed):
    rng = np.random.default_rng(seed)

    def fitness(p):
        return -(10 * p.shape[1] + (p ** 2 - 10 * np.cos(2 * np.pi * p)).sum(1))

    pop = rng.uniform(-5, 5, (40, 5))
    for _ in range(49):
        parents = pop[np.argsort(fitness(pop))[-10:]]
        children = parents[rng.integers(0, 10, 30)] + rng.normal(0, params["sigma"], (30, 5))
        pop = np.r_[parents, np.clip(children, -5, 5)]
    return float(fitness(pop).max())


def hopfield_score(params, seed):
    rng = np.random.default_rng(seed)
    stored = rng.choice([-1, 1], (8, 64))
    weights = stored.T @ stored / 64.0
    np.fill_diagonal(weights, 0)
    right = 0
    for _ in range(100):
        k = rng.integers(8)
        state = stored[k] * np.where(rng.random(64) < 0.25, -1, 1)
        for _ in range(params["sweeps"]):
            for i in range(64):
                state[i] = 1 if weights[i] @ state >= 0 else -1
        right += np.array_equal(state, stored[k])
    return right / 100


SPACE = {
    "evolution_mutation_size": (evolution_score, {"sigma": 0.3},
                                [{"sigma": v} for v in (0.1, 0.6, 1.0, 1.5)]),
    "hopfield_update_rounds": (hopfield_score, {"sweeps": 5},
                               [{"sweeps": v} for v in (1, 2, 10)]),
}


def local_model(prompt: str, url: str = "http://127.0.0.1:11434/api/generate",
                model: str = "llama3.2") -> str | None:
    """Ask a local Ollama model. Returns None if it is not available."""
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)["response"]
    except (OSError, ValueError, KeyError):
        return None


def propose(open_trials: list[str], ask=local_model) -> str:
    """The model's choice is used only if it names a real open trial."""
    answer = ask("Reply with only one item, the most promising to test:\n" + "\n".join(open_trials))
    return answer.strip() if answer and answer.strip() in open_trials else open_trials[0]


def research(minutes: float = 10, folder: str = "docs", space=None, ask=local_model) -> list[dict]:
    space = space or SPACE
    Path(folder).mkdir(exist_ok=True)
    memory = Memory(str(Path(folder) / "research.db"))
    board = Board(str(Path(folder) / "research.db"))
    end = time.monotonic() + 60 * minutes
    trials, block = {}, 1000
    for name, spec in space.items():
        for value in spec[2]:
            block += 40  # every trial gets its own seeds
            key = f"{name} {json.dumps(value)} vs {json.dumps(spec[1])} seeds={block} v1"
            trials[key] = (name, value, block)
    while time.monotonic() < end:
        open_trials = [k for k in trials if memory.recall("semantic", k) is None]
        if not open_trials:
            break
        key = propose(open_trials, ask)
        name, change, start = trials[key]
        score, current, _ = space[name]
        gain, low = compare(score, {**current, **change}, current, range(start, start + 20))
        result = {"trial": key, "gain": gain, "low": low}
        claim = board.post("proposer", f"{key} is better than {json.dumps(current)}", result)
        passed = low > 0
        if passed:
            result["repeat_gain"], result["repeat_low"] = compare(
                score, {**current, **change}, current, range(start + 20, start + 40))
            passed = result["repeat_low"] > 0
        board.review(claim, "validator", passed, "repeated on unseen seeds" if passed else "not confirmed")
        result["confirmed"] = passed
        memory.add("semantic", key, result)
    done = [memory.recall("semantic", k) for k in trials]
    done = [d for d in done if d]
    lines = ["# Autonomous research", "", "| Trial | Gain | Confirmed |", "|---|---|---|"]
    lines += [f"| `{d['trial']}` | {d['gain']:+.3f} | {d['confirmed']} |" for d in done]
    (Path(folder) / "autonomous_research.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    memory.db.close()
    board.db.close()
    return done


if __name__ == "__main__":
    for row in research(float(sys.argv[1]) if len(sys.argv) > 1 else 10):
        print(row)
