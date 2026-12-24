"""Self-change: mutate the architecture, keep what is not beaten on all of solving, cost and calibration."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .mind import MODULES

CHOICES = {"cycles": (1, 2, 3), "broadcast": (True, False), "attention": ("self", "fixed"),
           "allocation": ("self", "equal"), "ignition": (0.4, 0.6, 0.8, 2.0), "skill_limit": (8, 24, 48),
           "eviction": ("useful", "oldest"), "abstraction": (True, False), "guide_top": (8, 14, 22),
           "second_look": (False,), "replay": (True, False)}  # second_look spends extra budget, so it is left out
SEARCH_SEEDS = range(100, 106)  # never used by the experiments


def mutate(genome, rng):
    child = dict(genome)
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < 0.3:
            modules = list(child.get("modules", MODULES))
            name = MODULES[rng.integers(len(MODULES))]
            if name in modules and len(modules) > 1:
                modules.remove(name)
            elif name not in modules:
                modules.append(name)
            elif len(modules) > 1:
                rng.shuffle(modules)
            child["modules"] = tuple(modules)
        else:
            field = list(CHOICES)[rng.integers(len(CHOICES))]
            child[field] = CHOICES[field][rng.integers(len(CHOICES[field]))]
    return child


def evaluate(genome, weights, pool):
    from .experiments import run_one

    frozen = tuple(sorted(genome.items()))
    outputs = list(pool.map(run_one, [(frozen, "std", s, weights) for s in SEARCH_SEEDS]))
    mean = lambda k: float(np.mean([o["familiar"][k] for o in outputs]))
    return {"solve": mean("solve"), "cost": mean("cost"), "brier": mean("brier_conf")}


def fitness(score):
    return score["solve"] - score["cost"] / 100000 - score["brier"] / 20


def beats(a, b):
    ge = a["solve"] >= b["solve"] and a["cost"] <= b["cost"] and a["brier"] <= b["brier"]
    return ge and a != b


def evolve(weights, generations=8, children=8, seed=0):
    rng = np.random.default_rng(seed)
    with ProcessPoolExecutor() as pool:
        archive = [({}, evaluate({}, weights, pool))]
        log, tried = [], {()}
        for generation in range(generations):
            parents = sorted(archive, key=lambda g: -fitness(g[1]))[:3]
            for _ in range(children):
                genome = mutate(parents[rng.integers(len(parents))][0], rng)
                frozen = tuple(sorted(genome.items()))
                if frozen in tried:
                    continue
                tried.add(frozen)
                score = evaluate(genome, weights, pool)
                if not any(beats(old, score) for _, old in archive):
                    archive = [(g, s) for g, s in archive if not beats(score, s)] + [(genome, score)]
            best = max(archive, key=lambda g: fitness(g[1]))
            log.append({"generation": generation + 1, "tried": len(tried), "front": len(archive), **best[1]})
    best = max(archive, key=lambda g: fitness(g[1]))
    return {"best": best[0], "score": best[1], "log": log,
            "front": [{"genome": g, **s} for g, s in archive]}
