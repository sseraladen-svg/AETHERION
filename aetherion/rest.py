"""The remaining directive items, each as one small experiment with a strong simple baseline.

Same contract: f(seed) -> {"method": score, "baseline": score}, higher is better.
"""
from __future__ import annotations

import itertools

import numpy as np

from .experiments import _accuracy, _train
from .mind import Grid, Mind
from .core import Memory


def consolidation(seed: int) -> dict:
    """Drifting values seen with noise. One running summary per key vs keeping recent episodes
    (best window of 5, 10 or 20)."""
    rng = np.random.default_rng(seed)
    value = rng.normal(size=50)
    summary, history, error = np.zeros(50), [], 0.0
    errors = {5: 0.0, 10: 0.0, 20: 0.0}
    for t in range(200):
        value = value + 0.05 * rng.normal(size=50)
        seen = value + 0.5 * rng.normal(size=50)
        summary = seen if t == 0 else summary + 0.1 * (seen - summary)
        history.append(seen)
        error += np.mean((summary - value) ** 2)
        for n in errors:
            errors[n] += np.mean((np.mean(history[-n:], axis=0) - value) ** 2)
    return {"method": -float(error / 200), "baseline": -float(min(errors.values()) / 200)}


def perception(seed: int) -> dict:
    """Find which of 3 small shapes is in a noisy 8x8 image. Sliding filters learned from 60 images
    vs nearest neighbour over shifted copies of the same images."""
    rng = np.random.default_rng(seed)
    shapes = [np.ones((1, 4)), np.ones((4, 1)), np.ones((2, 2))]

    def image(k):
        img = 0.4 * rng.normal(size=(8, 8))
        h, w = shapes[k].shape
        r, c = rng.integers(0, 9 - h), rng.integers(0, 9 - w)
        img[r:r + h, c:c + w] += shapes[k]
        return img

    train_y, test_y = rng.integers(0, 3, 60), rng.integers(0, 3, 200)
    train = np.array([image(k) for k in train_y])
    shifted = np.array([np.roll(img, (a, b), (0, 1)).ravel()
                        for img in train for a in range(-2, 3) for b in range(-2, 3)])
    labels = np.repeat(train_y, 25)
    def windows(img):
        return np.lib.stride_tricks.sliding_window_view(img, (4, 4)).reshape(-1, 16)

    padded = [np.pad(img, 2) for img in train]
    templates = []
    for k in range(3):  # align each class's 4x4 patches and average them
        mine = [windows(p) for p, label in zip(padded, train_y) if label == k]
        template = max(mine[0], key=lambda w: (w ** 2).sum())
        for _ in range(5):
            template = np.mean([w[np.argmax(w @ template)] for w in mine], axis=0)
        templates.append(template)
    filtered = near = 0
    for k in test_y:
        img = image(k)
        patches = windows(np.pad(img, 2))
        scores = [(patches @ t).max() - 0.5 * t @ t for t in templates]
        filtered += int(np.argmax(scores)) == k
        near += labels[((shifted - img.ravel()) ** 2).sum(1).argmin()] == k
    return {"method": filtered / 200, "baseline": near / 200}


def _low_rank(rng, n, basis):
    z = rng.normal(size=(n, len(basis)))
    return z @ basis + rng.normal(size=(n, basis.shape[1])), z


def representation(seed: int) -> dict:
    """1000 unlabelled and 20 labelled examples. Compress first (PCA) vs regularised raw inputs."""
    rng = np.random.default_rng(seed)
    basis = 2 * rng.normal(size=(3, 30))
    direction = rng.normal(size=3)
    pool, _ = _low_rank(rng, 1000, basis)
    x, z = _low_rank(rng, 20, basis)
    test, test_z = _low_rank(rng, 1000, basis)
    y, truth = np.sign(z @ direction), np.sign(test_z @ direction)
    parts = np.linalg.svd(pool - pool.mean(0), full_matrices=False)[2][:3]

    def ridge(a, b, lam):
        return float((np.sign(b @ np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ y)) == truth).mean())

    return {"method": ridge(x @ parts.T, test @ parts.T, 1.0),
            "baseline": max(ridge(x, test, lam) for lam in (0.1, 1, 10, 100, 1000, 10000))}  # favours the baseline


def metacognition(seed: int) -> dict:
    """Predict which answers will be wrong: distance to training data vs model confidence.
    Score = chance a wrong answer is ranked as more doubtful than a right one."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (100, 2))
    test = rng.uniform(-2, 2, (1000, 2))
    label = lambda p: (p[:, 1] > np.sin(2 * p[:, 0])).astype(float)
    add = lambda p: np.c_[p, np.ones(len(p))]
    logit = add(test) @ _train(add(x), label(x), np.zeros(3))
    wrong = (logit > 0) != label(test)
    distance = np.sqrt(((test[:, None] - x[None]) ** 2).sum(-1)).min(1)

    def ranking(doubt):
        return float((doubt[wrong][:, None] > doubt[~wrong][None]).mean())

    nearest = np.argsort(((test[:, None] - x[None]) ** 2).sum(-1), axis=1)[:, :5]
    disagree = np.abs(1 / (1 + np.exp(-np.clip(logit, -30, 30))) - label(x)[nearest].mean(1))
    return {"method": ranking(distance), "baseline": max(ranking(-np.abs(logit)), ranking(disagree))}


def goal_management(seed: int) -> dict:
    """Pick goals with values and costs within a time budget. Exact search vs value-per-cost.
    Textbook: exact search cannot do worse."""
    rng = np.random.default_rng(seed)
    value, cost = rng.uniform(1, 10, 10), rng.integers(1, 10, 10)
    exact = max(value[list(s)].sum() for n in range(11) for s in itertools.combinations(range(10), n)
                if cost[list(s)].sum() <= 20)
    left, total = 20, 0.0
    for i in np.argsort(-value / cost):
        if cost[i] <= left:
            left, total = left - cost[i], total + value[i]
    return {"method": float(exact), "baseline": float(total)}


def online(seed: int) -> dict:
    """A slowly rotating boundary. Update per example vs refit on a recent window (best of 3 sizes)."""
    def run(window):
        rng = np.random.default_rng(seed)
        w, recent, right = np.zeros(2), [], 0
        for t in range(1000):
            x = rng.normal(size=2)
            y = float(x @ [np.cos(t / 150), np.sin(t / 150)] > 0)
            right += (x @ w > 0) == y
            if window is None:
                w = w + 0.5 * (y - 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))) * x
                continue
            recent = (recent + [(x, y)])[-window:]
            if t % 5 == 4:
                xs, ys = np.array([r[0] for r in recent]), np.array([r[1] for r in recent])
                w = _train(xs, ys, np.zeros(2), epochs=50, lr=1.0)
        return float(right / 1000)

    return {"method": run(None), "baseline": max(run(n) for n in (15, 40, 100))}


def self_supervised(seed: int) -> dict:
    """Learn features by predicting one half of the inputs from the other, vs PCA features."""
    rng = np.random.default_rng(seed)
    basis = 2 * rng.normal(size=(3, 30))
    direction = rng.normal(size=3)
    pool, _ = _low_rank(rng, 1000, basis)
    x, z = _low_rank(rng, 20, basis)
    test, test_z = _low_rank(rng, 1000, basis)
    y, truth = (z @ direction > 0).astype(float), (test_z @ direction > 0).astype(float)
    left, right = pool[:, :15], pool[:, 15:]
    predict = np.linalg.lstsq(left, right, rcond=None)[0]
    predict_back = np.linalg.lstsq(right, left, rcond=None)[0]
    first = np.linalg.svd(left @ predict, full_matrices=False)[2][:3]
    second = np.linalg.svd(right @ predict_back, full_matrices=False)[2][:3]
    learned = lambda a: np.c_[a[:, :15] @ predict @ first.T, a[:, 15:] @ predict_back @ second.T] / 10
    parts = np.linalg.svd(pool, full_matrices=False)[2][:3]
    pca = lambda a: a @ parts.T / 10

    def score(features):
        return _accuracy(features(test), truth, _train(features(x), y, np.zeros(features(x).shape[1])))

    return {"method": score(learned), "baseline": score(pca)}


def reinforcement(seed: int) -> dict:
    """6x6 maze, 1500 steps. Q-learning vs remembering a map and planning."""
    grid = Grid(np.random.default_rng(seed), size=6)
    rng = np.random.default_rng(seed + 1)
    q = np.ones((6, 6, 4))  # optimistic start values drive exploration
    s, reached = (0, 0), 0
    for _ in range(1500):
        a = int(rng.choice(np.flatnonzero(q[s] == q[s].max())))
        n = grid.step(s, a)
        done = n == grid.goal
        target = 1.0 if done else 0.95 * q[n].max()
        q[s][a] += 0.5 * (target - q[s][a])
        s, reached = ((0, 0), reached + 1) if done else (n, reached)
    mind = Mind(Memory(), np.random.default_rng(seed + 1), optimism=True)
    return {"method": float(reached), "baseline": float(mind.live(grid, 1500))}


def curriculum(seed: int) -> dict:
    """Same examples and steps: easy (far from the boundary) first vs shuffled."""
    rng = np.random.default_rng(seed)
    true = rng.normal(size=10)
    x = rng.normal(size=(200, 10))
    y = (x @ true + 0.5 * rng.normal(size=200) > 0).astype(float)
    test = rng.normal(size=(2000, 10))

    def fit(order):
        w = np.zeros(10)
        for i in order:
            w += 0.1 * (y[i] - 1 / (1 + np.exp(-np.clip(x[i] @ w, -30, 30)))) * x[i]
        return _accuracy(test, test @ true > 0, w)

    easy = np.argsort(-np.abs(x @ true))  # uses the true rule: an idealised teacher
    return {"method": fit(easy), "baseline": fit(rng.permutation(200))}


# ---------- simulated quantum circuits ----------
def _ry_all(state, angles):
    for k, t in enumerate(angles):
        c, s = np.cos(t / 2), np.sin(t / 2)
        state = np.moveaxis(np.tensordot([[c, -s], [s, c]], state, (1, k)), 0, k)
    return state


def quantum_generative(seed: int) -> dict:
    """Learn a distribution over 8 outcomes from 30 samples. Circuit vs smoothed counts."""
    rng = np.random.default_rng(seed)
    truth = rng.dirichlet(np.ones(8) * 0.5)
    counts = np.bincount(rng.choice(8, 30, p=truth), minlength=8)
    data = counts / 30
    index = np.indices((2, 2, 2))
    signs = (-1.0) ** (index[0] * index[1] + index[1] * index[2])

    def model(t):
        state = np.zeros((2, 2, 2))
        state[0, 0, 0] = 1
        state = _ry_all(state, t[:3]) * signs
        return _ry_all(_ry_all(state, t[3:6]) * signs, t[6:]).ravel() ** 2

    loss = lambda t: -float(data @ np.log(model(t) + 1e-9))
    t = rng.uniform(-1, 1, 9)
    for _ in range(100):
        t -= 0.2 * np.array([(loss(t + d) - loss(t - d)) / 2e-4 for d in np.eye(9) * 1e-4])
    divergence = lambda p: float(truth @ np.log((truth + 1e-12) / (p + 1e-9)))
    return {"method": -divergence(model(t)), "baseline": -divergence((counts + 0.5) / 34)}


def quantum_optimisation(seed: int) -> dict:
    """MaxCut on 8 nodes: one-layer QAOA (simulated, best of its 100 likeliest samples) vs local search."""
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if rng.random() < 0.5]
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    cut = sum((bits[:, i] != bits[:, j]).astype(float) for i, j in edges) + np.zeros(256)

    def probabilities(g, b):
        state = (np.exp(-1j * g * cut) / 16).reshape([2] * 8)
        gate = np.array([[np.cos(b), -1j * np.sin(b)], [-1j * np.sin(b), np.cos(b)]])
        for k in range(8):
            state = np.moveaxis(np.tensordot(gate, state, (1, k)), 0, k)
        p = np.abs(state.ravel()) ** 2
        return p / p.sum()

    best = max(((g, b) for g in np.linspace(0.1, 1.5, 10) for b in np.linspace(0.1, 1.5, 10)),
               key=lambda a: probabilities(*a) @ cut)
    samples = rng.choice(256, 100, p=probabilities(*best))
    local = 0.0
    for _ in range(5):
        side = int(rng.integers(256))
        while True:
            better = max((side ^ (1 << k) for k in range(8)), key=lambda s: cut[s])
            if cut[better] <= cut[side]:
                break
            side = better
        local = max(local, cut[side])
    return {"method": float(cut[samples].max()), "baseline": float(local)}


def quantum_reinforcement(seed: int) -> dict:
    """4 situations, 2 actions, reward by feedback. One-qubit circuit policy vs a reward table."""
    truth = np.random.default_rng(seed).integers(0, 2, 4)

    def run(quantum):
        rng = np.random.default_rng(seed + 1)
        theta, table, total = np.full(4, np.pi / 2), np.ones((4, 2)), 0
        tries = np.zeros((4, 2))
        for _ in range(400):
            s = int(rng.integers(4))
            if quantum:
                p = np.sin(theta[s] / 2) ** 2
                a = int(rng.random() < p)
            else:
                a = int(table[s].argmax())  # optimistic start, then sample averages
            r = int(rng.random() < (0.9 if a == truth[s] else 0.1))
            total += r
            if quantum:
                slope = 0.5 * np.sin(theta[s])
                theta[s] = np.clip(theta[s] + 0.3 * (r - 0.5) * (slope / max(p, 0.05) if a else
                                                               -slope / max(1 - p, 0.05)), 0.05, np.pi - 0.05)
            else:
                tries[s, a] += 1
                table[s, a] += (r - table[s, a]) / (tries[s, a] + 1)
        return total / 400

    return {"method": run(True), "baseline": run(False)}


def causal_discovery(seed: int) -> dict:
    """Which pairs of 4 variables are directly linked? Partial correlation vs plain correlation,
    both with their best cut chosen on 50 training graphs. Textbook linear data."""
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(range(4), 2))

    def graph():
        links = np.triu(rng.random((4, 4)) < 0.5, 1)
        x = rng.normal(size=(500, 4))
        for j in range(4):
            x[:, j] += x[:, :j] @ (links[:j, j] * 0.8)
        corr = np.corrcoef(x.T)
        inv = np.linalg.inv(corr)
        partial = np.abs(inv / np.sqrt(np.outer(np.diag(inv), np.diag(inv))))
        return ([links[p] for p in pairs], [partial[p] for p in pairs], [abs(corr[p]) for p in pairs])

    train, test = [graph() for _ in range(50)], [graph() for _ in range(100)]

    def score(column):
        flat = lambda data, i: np.concatenate([g[i] for g in data])
        cut = max(np.linspace(0.02, 0.8, 79),
                  key=lambda c: ((flat(train, column) > c) == flat(train, 0)).mean())
        return float(((flat(test, column) > cut) == flat(test, 0)).mean())

    return {"method": score(1), "baseline": score(2)}


REST = {f.__name__: f for f in (
    consolidation, perception, representation, metacognition, goal_management, online,
    self_supervised, reinforcement, curriculum, quantum_generative, quantum_optimisation,
    quantum_reinforcement, causal_discovery)}
