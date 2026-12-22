"""Substitute labs for items that need hardware or tools we do not have. All are small simulations.

Same contract: f(seed) -> {"method": score, "baseline": score}, higher is better.
"""
from __future__ import annotations

import itertools

import numpy as np


# ---------- theorem proving: DPLL search vs full truth table ----------
def dpll(clauses, count):
    """True if the clauses can all be satisfied. count[0] records search nodes."""
    count[0] += 1
    if not clauses:
        return True
    if frozenset() in clauses:
        return False
    unit = next((c for c in clauses if len(c) == 1), None)
    choices = [next(iter(unit))] if unit else [next(iter(clauses[0])), -next(iter(clauses[0]))]
    for lit in choices:
        reduced = [c - {-lit} for c in clauses if lit not in c]
        if dpll(reduced, count):
            return True
    return False


def proves(premises, goal, count=None):
    """Premises entail the goal literal if premises plus its negation cannot be satisfied."""
    clauses = [frozenset(c) for c in premises] + [frozenset([-goal])]
    return not dpll(clauses, count if count is not None else [0])


def theorem_proving(seed: int) -> dict:
    """Random 3-literal problems, 10 variables. Score = minus work done. Answers must agree."""
    rng = np.random.default_rng(seed)
    search = table = 0
    for _ in range(20):
        clauses = [frozenset(int(v) * int(rng.choice([-1, 1]))
                             for v in rng.choice(range(1, 11), 3, replace=False)) for _ in range(42)]
        nodes = [0]
        found = dpll(clauses, nodes)
        search += nodes[0]
        truth = False
        for bits in itertools.product([False, True], repeat=10):  # stops at first solution
            table += 1
            if all(any(bits[abs(x) - 1] == (x > 0) for x in c) for c in clauses):
                truth = True
                break
        if found != truth:
            raise AssertionError("prover disagrees with truth table")
    return {"method": -search / 20, "baseline": -table / 20}


# ---------- robotics: a simulated 2-joint arm ----------
def _hand(q):
    return np.stack([np.cos(q[..., 0]) + np.cos(q.sum(-1)),
                     np.sin(q[..., 0]) + np.sin(q.sum(-1))], -1)


def robot_arm(seed: int) -> dict:
    """Learn from 200 random movements, reach 50 targets. Method corrects the nearest remembered
    pose using a local forward model; baseline fits hand position -> pose locally. Score = minus distance."""
    rng = np.random.default_rng(seed)
    poses = rng.uniform(0, np.pi, (200, 2))
    hands = _hand(poses)
    method = baseline = 0.0
    for target in _hand(rng.uniform(0.2, np.pi - 0.2, (50, 2))):
        near = np.argsort(((hands - target) ** 2).sum(1))[:8]
        best = near[0]
        design = np.c_[poses[near] - poses[best], np.ones(8)]
        model = np.linalg.lstsq(design, hands[near], rcond=None)[0]
        step = np.linalg.lstsq(model[:2].T, target - model[2], rcond=None)[0]
        q = poses[best] + np.clip(step, -0.5, 0.5)
        method += np.linalg.norm(_hand(q) - target)
        inverse = np.linalg.lstsq(np.c_[hands[near] - target, np.ones(8)], poses[near], rcond=None)[0]
        baseline += np.linalg.norm(_hand(inverse[2]) - target)
    return {"method": -float(method / 50), "baseline": -float(baseline / 50)}


# ---------- quantum error correction (classical simulation of bit flips) ----------
def error_correction(seed: int) -> dict:
    """3-qubit repetition code vs one bare qubit, flip chance 0.1. Textbook check (3 bits against 1); bit flips only."""
    rng = np.random.default_rng(seed)
    flips = rng.random((2000, 3)) < 0.1
    return {"method": float((flips.sum(1) < 2).mean()), "baseline": float((~flips[:, 0]).mean())}


# ---------- associative memory with Hebbian learning ----------
def hopfield(seed: int) -> dict:
    """Recover a stored 64-bit pattern from a 25% corrupted copy, vs nearest stored pattern."""
    rng = np.random.default_rng(seed)
    stored = rng.choice([-1, 1], (8, 64))
    weights = stored.T @ stored / 64.0
    np.fill_diagonal(weights, 0)
    right_net = right_near = 0
    for _ in range(100):
        k = rng.integers(8)
        noisy = stored[k] * np.where(rng.random(64) < 0.25, -1, 1)
        state = noisy.copy()
        for _ in range(5):
            for i in range(64):
                state[i] = 1 if weights[i] @ state >= 0 else -1
        right_net += np.array_equal(state, stored[k])
        right_near += np.argmax(stored @ noisy) == k
    return {"method": right_net / 100, "baseline": right_near / 100}


# ---------- genetic programming: discover a formula ----------
def _grow(rng, depth=3):
    if depth == 0 or rng.random() < 0.3:
        return "x" if rng.random() < 0.7 else float(rng.uniform(-2, 2))
    op = rng.choice(["add", "mul", "sin"])
    if op == "sin":
        return (op, _grow(rng, depth - 1))
    return (op, _grow(rng, depth - 1), _grow(rng, depth - 1))


def _value(tree, x):
    if isinstance(tree, str):
        return x
    if isinstance(tree, float):
        return np.full_like(x, tree)
    if tree[0] == "sin":
        return np.sin(_value(tree[1], x))
    a, b = _value(tree[1], x), _value(tree[2], x)
    return np.clip(a + b if tree[0] == "add" else a * b, -1e6, 1e6)


def _mutate(tree, rng):
    if rng.random() < 0.2 or not isinstance(tree, tuple):
        return _grow(rng, 2)
    i = int(rng.integers(1, len(tree)))
    return tree[:i] + (_mutate(tree[i], rng),) + tree[i + 1:]


def _depth(tree):
    return 1 + max(map(_depth, tree[1:])) if isinstance(tree, tuple) else 0


def genetic_programming(seed: int) -> dict:
    """Fit sin(2x) + x*x on [-2, 2], test on [-3, 3]. Baseline: best polynomial up to degree 9."""
    rng = np.random.default_rng(seed)

    def target(x):
        return np.sin(2 * x) + x * x

    x, check, test = rng.uniform(-2, 2, 40), rng.uniform(-2, 2, 40), np.linspace(-3, 3, 200)

    def error(tree):
        return float(np.mean((_value(tree, x) - target(x)) ** 2)) + 0.001 * _depth(tree)

    pop = [_grow(rng) for _ in range(200)]
    for _ in range(30):
        parents = sorted(pop, key=error)[:40]
        pop = parents + [t if _depth(t) <= 6 else parents[0]
                         for t in (_mutate(parents[rng.integers(40)], rng) for _ in range(160))]
    best = min(pop, key=error)
    fits = [np.polyfit(x, target(x), d) for d in range(1, 10)]
    poly = min(fits, key=lambda c: np.mean((np.polyval(c, check) - target(check)) ** 2))

    def score(prediction):  # capped so one wild extrapolation does not dominate
        return -float(min(np.mean((prediction - target(test)) ** 2), 100.0))

    return {"method": score(_value(best, test)), "baseline": score(np.polyval(poly, test))}


# ---------- counterfactual reasoning ----------
def counterfactual(seed: int) -> dict:
    """What would this case's Y have been with a different X? Keep the case's own noise
    (method) or predict the population average (baseline). Textbook check."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=500)
    noise = rng.normal(size=500)
    y = 2 * x + noise
    slope, start = np.polyfit(x, y, 1)
    new_x = rng.normal(size=500)
    truth = 2 * new_x + noise
    return {"method": -float(np.mean((y + slope * (new_x - x) - truth) ** 2)),
            "baseline": -float(np.mean((slope * new_x + start - truth) ** 2))}


LABS = {
    "theorem_proving_dpll": theorem_proving,
    "robot_arm_local_model": robot_arm,
    "error_correction_code": error_correction,
    "hopfield_memory": hopfield,
    "genetic_programming": genetic_programming,
    "counterfactual": counterfactual,
}
