"""Self-modification with fixed limits.

The program rewrites ONE function (how the maze agent ranks unexplored moves), using only
+, -, *, min, max, the two inputs and small numbers. It cannot touch its tests or limits, and
this module makes no network or shell calls. A new version is kept only if it beats the current
one on development mazes and again on unseen mazes. Every attempt is logged.

Usage: python -m aetherion.evolve [attempts]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .core import Memory
from .mind import Grid, Mind

OPS = {"+": "({} + {})", "-": "({} - {})", "*": "({} * {})", "min": "min({}, {})", "max": "max({}, {})"}
LEAVES = ("depth", "dist", 1, 2, 3)
START = ("+", "depth", "dist")


def check(tree, level=0):
    """Reject anything outside the grammar before it can become code."""
    if level > 4:
        raise ValueError("rule too deep")
    if isinstance(tree, (str, int)) and tree in LEAVES:
        return tree
    if isinstance(tree, tuple) and len(tree) == 3 and tree[0] in OPS:
        check(tree[1], level + 1)
        check(tree[2], level + 1)
        return tree
    raise ValueError(f"not allowed: {tree!r}")


def source(tree) -> str:
    def expr(t):
        return OPS[t[0]].format(expr(t[1]), expr(t[2])) if isinstance(t, tuple) else str(t)

    return f"def rule(depth, dist):\n    return {expr(check(tree))}\n"


def load(tree):
    space = {"__builtins__": {}, "min": min, "max": max}
    exec(source(tree), space)  # safe: source() only emits the checked grammar
    return space["rule"]


def mutate(tree, rng, level=0):
    if isinstance(tree, tuple) and rng.random() < 0.6:
        side = int(rng.integers(1, 3))
        parts = list(tree)
        parts[side] = mutate(tree[side], rng, level + 1)
        return tuple(parts)

    def grow(depth):
        if depth >= 4 or rng.random() < 0.5:
            return LEAVES[int(rng.integers(len(LEAVES)))]
        return (list(OPS)[int(rng.integers(len(OPS)))], grow(depth + 1), grow(depth + 1))

    return grow(level)


def play(tree, seed: int) -> int:
    grid = Grid(np.random.default_rng(seed))
    mind = Mind(Memory(), np.random.default_rng(seed + 1000), optimism=True, rule=load(tree))
    return mind.live(grid, 500)


def gain(new, old, seeds, mapper) -> tuple[float, float]:
    """Mean gain and lower end of its 95% interval over 20 mazes."""
    d = np.array(list(mapper(partial(play, new), seeds))) - np.array(list(mapper(partial(play, old), seeds)))
    assert len(d) == 20, "t value is for 20 mazes"
    return float(d.mean()), float(d.mean() - 2.093 * d.std(ddof=1) / np.sqrt(20))


def evolve(attempts: int = 150, seed: int = 0, mapper=map, start=START):
    rng = np.random.default_rng(seed)
    best, log, tried = start, [], {source(start)}
    for number in range(attempts):
        candidate = mutate(best, rng)
        code = source(candidate) if _fits(candidate) else None
        if code is None or code in tried:
            continue
        tried.add(code)
        dev, low = gain(candidate, best, range(20), mapper)
        entry = {"attempt": number, "rule": code.split("return ")[1].strip(), "dev_gain": dev, "kept": False}
        if low > 0:
            block = 10000 + 20 * number
            entry["unseen_gain"], unseen_low = gain(candidate, best, range(block, block + 20), mapper)
            if unseen_low > 0:
                best, entry["kept"] = candidate, True
        log.append(entry)
    return best, log


def _fits(tree) -> bool:
    try:
        check(tree)
        return True
    except ValueError:
        return False


def main(attempts: int = 150) -> None:
    with ProcessPoolExecutor() as pool:
        best, log = evolve(attempts, mapper=pool.map)
        final, low = gain(best, START, range(90000, 90020), pool.map)
        weak, weak_log = evolve(attempts, mapper=pool.map, start="depth")  # can the loop improve at all?
        weak_gain, weak_low = gain(weak, "depth", range(91000, 91020), pool.map)
    kept = [e for e in log if e["kept"]]
    Path("aetherion/evolved_rule.py").write_text(
        '"""Written by aetherion.evolve. Do not edit by hand."""\n\n\n' + source(best), encoding="utf-8")
    Path("docs/evolution_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    lines = ["# Self-modification run", "",
             f"Rules tried: {len(log)}. Kept: {len(kept)}. Rejected: {len(log) - len(kept)}.",
             f"Passed the first test but failed on unseen mazes: "
             f"{sum('unseen_gain' in e and not e['kept'] for e in log)}.",
             f"Final rule against the starting rule on 20 more mazes: {final:+.2f} goals "
             f"(95% lower bound {low:+.2f}).", "", "## Final rule", "```python", source(best).rstrip(), "```",
             "", "## Accepted changes", ""]
    lines += [f"- attempt {e['attempt']}: `{e['rule']}` (+{e['unseen_gain']:.2f} on unseen mazes)" for e in kept]
    lines += ["", "## Control: start from a weak rule (`depth` only)", "",
              f"Kept {sum(e['kept'] for e in weak_log)} of {len(weak_log)} changes. It ended at "
              f"`{source(weak).split('return ')[1].strip()}`, {weak_gain:+.2f} goals over the weak rule "
              f"on 20 more mazes (95% lower bound {weak_low:+.2f})."]
    lines += [f"- attempt {e['attempt']}: `{e['rule']}` (+{e['unseen_gain']:.2f} on unseen mazes)"
              for e in weak_log if e["kept"]]
    Path("docs/evolution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
