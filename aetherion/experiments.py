"""Small experiments. Each compares a method with a baseline on the same data.

Every function takes a seed and returns {"method": score, "baseline": score}.
Higher is always better.
"""
from __future__ import annotations

import numpy as np

from .core import Memory
from .mind import Grid, Mind


# ---------- shared: tiny logistic regression ----------
def _train(x, y, w, epochs=200, lr=0.5):
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        w = w - lr * x.T @ (p - y) / len(y)
    return w


def _accuracy(x, y, w):
    return float(((x @ w > 0) == y).mean())


# ---------- 1. continual learning: replay vs none ----------
def continual(seed: int) -> dict:
    """Learn task A, then task B. Score = mean accuracy on both tasks afterwards."""
    rng = np.random.default_rng(seed)

    def task(flag):
        p = rng.uniform(-1, 1, (400, 2))
        t = np.full((400, 1), float(flag))
        return np.c_[p, np.ones(400), t, t * p], (p[:, flag] > 0).astype(float)

    (xa, ya), (xb, yb) = task(0), task(1)
    tests = [task(0), task(1)]
    wa = _train(xa, ya, np.zeros(6))
    own = [_train(x[:, :3], y, np.zeros(3)) for x, y in ((xa, ya), (xb, yb))]
    keep = rng.choice(400, 200, replace=False)
    replay = _train(np.r_[xb, xa[keep]], np.r_[yb, ya[keep]], wa.copy())

    def mean_score(w):
        return float(np.mean([_accuracy(x, y, w) for x, y in tests]))

    separate = float(np.mean([_accuracy(x[:, :3], y, w) for (x, y), w in zip(tests, own)]))
    return {"method": mean_score(replay), "baseline": separate}


# ---------- 2. world model: plan with a learned model vs random actions ----------
def world_model(seed: int) -> dict:
    """5x5 grid with a wall. Learn transitions from random play, then plan. Score = goals reached."""
    rng = np.random.default_rng(seed)
    size, goal = 5, (4, 4)
    walls = {(2, 1), (2, 2), (2, 3), (2, 4), (3, 1)}
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    def step(s, a):
        nxt = (min(max(s[0] + moves[a][0], 0), size - 1),
               min(max(s[1] + moves[a][1], 0), size - 1))
        return s if nxt in walls else nxt

    model = {}
    s = (0, 0)
    for _ in range(600):
        a = int(rng.integers(4))
        model[(s, a)] = step(s, a)
        s = model[(s, a)]

    def policy(start):
        frontier, seen = [(start, None)], {start}
        for state, first in frontier:
            for a in range(4):
                nxt = model.get((state, a))
                if nxt is None or nxt in seen:
                    continue
                if nxt == goal:
                    return a if first is None else first
                seen.add(nxt)
                frontier.append((nxt, a if first is None else first))
        return int(rng.integers(4))

    free = [(r, c) for r in range(size) for c in range(size) if (r, c) not in walls]
    starts = [free[i] for i in rng.integers(len(free), size=100)]

    visited: dict = {}

    def greedy(s):  # baseline: avoid visited cells, then get closer to the goal; no model
        def distance(a):
            n = step(s, a)
            return abs(n[0] - goal[0]) + abs(n[1] - goal[1]) + (n == s)
        return min(range(4), key=lambda a: (visited.get(step(s, a), 0), distance(a)))

    def success(choose):
        wins = 0
        for s in starts:
            visited.clear()
            for _ in range(14):
                visited[s] = visited.get(s, 0) + 1
                if s == goal:
                    break
                s = step(s, choose(s))
            wins += s == goal
        return wins / 100

    return {"method": success(policy), "baseline": success(greedy)}


# ---------- 3. quantum kernel vs classical RBF kernel (simulated) ----------
def _feature_state(x):
    """Exact 2-qubit statevector: RY encoding, CZ entangler, RY encoding again."""
    def ry(t):
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -s], [s, c]])

    layer = np.kron(ry(x[0]), ry(x[1]))
    cz = np.diag([1, 1, 1, -1])
    return layer @ cz @ layer @ np.array([1.0, 0, 0, 0])


def quantum(seed: int) -> dict:
    """XOR-like data. Kernel ridge classifier with quantum vs RBF kernel."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi / 2, np.pi / 2, (200, 2))
    y = np.where(x[:, 0] * x[:, 1] > 0, 1.0, -1.0)
    tr, te = slice(0, 100), slice(100, 200)

    def score(k):
        alpha = np.linalg.solve(k[tr, tr] + 0.01 * np.eye(100), y[tr])
        return float((np.sign(k[te, tr] @ alpha) == y[te]).mean())

    states = np.array([_feature_state(p) for p in x])
    rbf = np.exp(-((x[:, None] - x[None]) ** 2).sum(-1))
    return {"method": score((states @ states.T) ** 2), "baseline": score(rbf)}


# ---------- 4. spiking neuron vs spike counting ----------
def spiking(seed: int) -> dict:
    """Are spikes bunched or spread out? Baseline: most spikes in any 8-step window."""
    rng = np.random.default_rng(seed)
    trains, labels = np.zeros((400, 50)), rng.integers(0, 2, 400)
    for i, bunched in enumerate(labels):
        if bunched:
            start = rng.integers(0, 43)
            times = start + rng.choice(8, 5, replace=False)
        else:
            times = rng.choice(50, 5, replace=False)
        trains[i, times] = 1

    def peak(train):  # leaky integrate-and-fire neuron, highest voltage reached
        v = best = 0.0
        for spike in train:
            v = 0.7 * v + spike
            best = max(best, v)
        return best

    def best_threshold(feature):
        cuts = np.unique(feature[:200])
        cut = max(cuts, key=lambda c: ((feature[:200] >= c) == labels[:200]).mean())
        return float(((feature[200:] >= cut) == labels[200:]).mean())

    return {"method": best_threshold(np.array([peak(t) for t in trains])),
            "baseline": best_threshold(
                np.array([np.convolve(t, np.ones(8), "valid").max() for t in trains]))}


# ---------- 5. evolution vs coordinate hill climb, equal evaluation budget ----------
def evolution(seed: int) -> dict:
    """Maximise minus the Rastrigin function (many false peaks), 2000 evaluations each."""
    rng = np.random.default_rng(seed)

    def fitness(p):
        return -(10 * p.shape[1] + (p ** 2 - 10 * np.cos(2 * np.pi * p)).sum(1))

    pop = rng.uniform(-5, 5, (40, 5))
    for _ in range(49):
        parents = pop[np.argsort(fitness(pop))[-10:]]
        children = parents[rng.integers(0, 10, 30)] + rng.normal(0, 0.3, (30, 5))
        pop = np.r_[parents, np.clip(children, -5, 5)]
    used = 40 + 49 * 40  # every row is evaluated once per generation
    point = rng.uniform(-5, 5, 5)
    best = fitness(point[None])[0]
    for _ in range(used - 1):  # change one coordinate, keep it if not worse
        trial = point.copy()
        trial[rng.integers(5)] = rng.uniform(-5, 5)
        value = fitness(trial[None])[0]
        if value >= best:
            point, best = trial, value
    return {"method": float(fitness(pop).max()), "baseline": float(best)}


# ---------- 6. causal: intervention vs correlation ----------
def causal(seed: int) -> dict:
    """Z causes both X and Y. X may or may not cause Y. Score = fraction judged correctly.
    Baseline: regression on observed data that also includes Z."""
    rng = np.random.default_rng(seed)
    by_intervention = by_correlation = 0
    for _ in range(100):
        effect = float(rng.integers(0, 2))
        z = rng.normal(size=500)
        x = z + rng.normal(size=500)
        y = effect * x + 2 * z + rng.normal(size=500)
        adjusted = np.linalg.lstsq(np.c_[x, z, np.ones(500)], y, rcond=None)[0][0]
        by_correlation += (adjusted > 0.5) == bool(effect)
        forced = rng.normal(size=500)  # we set X ourselves, cutting the Z -> X link
        y_do = effect * forced + 2 * z + rng.normal(size=500)
        by_intervention += (np.polyfit(forced, y_do, 1)[0] > 0.5) == bool(effect)
    return {"method": by_intervention / 100, "baseline": by_correlation / 100}


# ---------- harder problems ----------
def five_tasks(seed: int) -> dict:
    """Five linear tasks learned one after another. Score = mean accuracy on all five.
    Method: shared plus per-task weights with replay. Baseline: per-task weights only, no replay."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(5, 5))

    def task(k):
        p = rng.uniform(-1, 1, (300, 5))
        base = np.c_[p, np.ones(300)]
        x = np.zeros((300, 36))
        x[:, :6], x[:, 6 * (k + 1): 6 * (k + 2)] = base, base
        return x, (p @ directions[k] > 0).astype(float)

    plain, replay, kept = np.zeros(36), np.zeros(36), []
    for k in range(5):
        x, y = task(k)
        xs, ys = [x] + [a for a, _ in kept], [y] + [b for _, b in kept]
        replay = _train(np.vstack(xs), np.concatenate(ys), replay)
        own = x.copy()
        own[:, :6] = 0
        plain = _train(own, y, plain)
        keep = rng.choice(300, 60, replace=False)
        kept.append((x[keep], y[keep]))
    tests = [task(k) for k in range(5)]

    def score(w, shared=True):
        return float(np.mean([_accuracy(x if shared else np.c_[0 * x[:, :6], x[:, 6:]], y, w)
                              for x, y in tests]))

    return {"method": score(replay), "baseline": score(plain, shared=False)}


def curiosity(seed: int) -> dict:
    """Unknown 10x10 maze, 1000 steps. Same memory and planner. Method searches for untried
    actions anywhere; baseline heads for untried moves near the goal."""
    grid = Grid(np.random.default_rng(seed))

    def live(**options):
        return Mind(Memory(), np.random.default_rng(seed + 1000), **options).live(grid)

    return {"method": live(), "baseline": live(optimism=True)}


def hidden_cause(seed: int) -> dict:
    """Z is not recorded; its strength and both noise sizes are unknown. Baseline: a classifier
    trained on 400 labelled trials using observed statistics only.
    The method gets interventional data; the baseline does not."""
    rng = np.random.default_rng(seed)

    def trial():
        effect = float(rng.integers(0, 2))
        strength, nx, ny = rng.uniform(0, 4), rng.uniform(0.5, 2), rng.uniform(0.5, 2)
        z = rng.normal(size=500)
        x = z + nx * rng.normal(size=500)
        y = effect * x + strength * z + ny * rng.normal(size=500)
        slope, start = np.polyfit(x, y, 1)
        rest = np.var(y - slope * x - start)
        stats = np.array([slope, np.var(x), rest])
        forced = rng.normal(size=250)
        y_do = effect * forced + strength * z[250:] + ny * rng.normal(size=250)
        return effect, np.r_[stats, stats ** 2, slope * stats[1:]], np.polyfit(forced, y_do, 1)[0]

    train = [trial() for _ in range(400)]
    test = [trial() for _ in range(100)]
    features = np.array([t[1] for t in train])
    mean, sd = features.mean(0), features.std(0)

    def prepare(rows):
        return np.c_[(np.array([t[1] for t in rows]) - mean) / sd, np.ones(len(rows))]

    w = _train(prepare(train), np.array([t[0] for t in train]), np.zeros(9), epochs=1000)
    truth = np.array([t[0] for t in test])
    slopes = np.array([t[2] for t in test])
    return {"method": float(((slopes > 0.5) == truth).mean()),
            "baseline": _accuracy(prepare(test), truth, w)}


EXPERIMENTS = {
    "five_task_replay": five_tasks,
    "curious_maze": curiosity,
    "hidden_cause": hidden_cause,
    "continual_replay": continual,
    "world_model_planning": world_model,
    "quantum_kernel": quantum,
    "spiking_timing": spiking,
    "evolution_search": evolution,
    "causal_intervention": causal,
}
