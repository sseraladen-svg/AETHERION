"""Self-improvement engine: propose a setting, test on development seeds, confirm on
unseen seeds, adopt it or keep the old one. It tunes parameters only; it does not edit code.
An adopted setting is a recommendation: experiments do not load it automatically."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import Memory
from .mind import Grid, Mind

DEV = range(0, 20)


def maze_score(params: dict, seed: int) -> float:
    grid = Grid(np.random.default_rng(seed))
    mind = Mind(Memory(), np.random.default_rng(seed + 1000),
                optimism=params["optimism"])
    return mind.live(grid, 500)


def compare(score, new: dict, old: dict, seeds) -> tuple[float, float]:
    """Mean gain and lower end of its 95% interval (20 paired seeds)."""
    d = np.array([score(new, s) - score(old, s) for s in seeds], dtype=float)
    assert len(d) == 20, "t value is for 20 seeds"
    return float(d.mean()), float(d.mean() - 2.093 * d.std(ddof=1) / np.sqrt(len(d)))


def improve(score, start: dict, candidates: list[dict]) -> tuple[dict, list[dict]]:
    best, history = dict(start), []
    for number, change in enumerate(candidates):
        trial = {**best, **change}
        if trial == best:
            continue
        gain, low = compare(score, trial, best, DEV)
        entry = {"tried": change, "dev_gain": gain, "dev_low": low, "adopted": False}
        if low > 0:
            entry["held_gain"], entry["held_low"] = compare(score, trial, best, range(500 + 20 * number, 520 + 20 * number))
            if entry["held_low"] > 0:
                best, entry["adopted"] = trial, True
        history.append(entry)
    return best, history


def main(out: str = "docs") -> None:
    best, history = improve(maze_score, {"optimism": False},
                            [{"optimism": True}])
    Path(out).mkdir(exist_ok=True)
    (Path(out) / "improvements.json").write_text(
        json.dumps({"best": best, "history": history}, indent=2), encoding="utf-8")
    print(best, history)


if __name__ == "__main__":
    main()
