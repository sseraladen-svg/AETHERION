"""Experiments for transfer, meta-learning, changing worlds, uncertainty and variational quantum circuits.

Same contract as experiments.py: f(seed) -> {"method": score, "baseline": score}, higher is better.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .core import Memory
from .experiments import _accuracy, _train
from .mind import Grid, Mind


def transfer(seed: int) -> dict:
    """Related source task (2000 examples), target task with 15. Fine-tune the source weights, or use them unchanged."""
    rng = np.random.default_rng(seed)
    source = rng.normal(size=10)
    target = source + 0.4 * rng.normal(size=10)

    def data(w, n):
        x = rng.normal(size=(n, 10))
        return x, (x @ w > 0).astype(float)

    pretrained = _train(*data(source, 2000), np.zeros(10))
    x, y = data(target, 15)
    test_x, test_y = data(target, 1000)
    return {"method": _accuracy(test_x, test_y, _train(x, y, pretrained.copy(), epochs=30)),
            "baseline": _accuracy(test_x, test_y, pretrained)}


def meta_learning(seed: int) -> dict:
    """Related regression tasks, 5 examples each. Reptile-learned start vs training on pooled tasks.
    Score = minus mean squared error on new tasks."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=8) * 2

    def task(n):
        w = centre + 0.5 * rng.normal(size=8)
        x = rng.normal(size=(n, 8))
        return x, x @ w, w

    def adapt(w, x, y, steps=20):
        for _ in range(steps):
            w = w - 0.05 * x.T @ (x @ w - y) / len(y)
        return w

    meta = np.zeros(8)
    pooled_x, pooled_y = [], []
    for _ in range(100):
        x, y, _w = task(10)
        meta += 0.1 * (adapt(meta, x, y) - meta)
        pooled_x.append(x)
        pooled_y.append(y)
    pooled = np.linalg.lstsq(np.vstack(pooled_x), np.concatenate(pooled_y), rcond=None)[0]

    def error(start):
        r = np.random.default_rng(seed + 5000)
        total = 0.0
        for _ in range(50):
            w = centre + 0.5 * r.normal(size=8)
            x, test = r.normal(size=(5, 8)), r.normal(size=(100, 8))
            total += np.mean((test @ adapt(start, x, x @ w) - test @ w) ** 2)
        return total / 50

    return {"method": -float(error(meta)), "baseline": -float(error(pooled))}


def changing_world(seed: int, share: float | None = 0.03, retry: bool = False) -> dict:
    """A share of cells flips (None = a whole new maze). Keep the old map, or wipe it and explore
    toward the goal."""
    first = Grid(np.random.default_rng(seed))
    second = Grid(np.random.default_rng(seed + 7000))
    if share is not None:
        rng = np.random.default_rng(seed + 9000)
        cells = [(r, c) for r in range(10) for c in range(10) if (r, c) not in ((0, 0), first.goal)]
        while True:
            flips = {cells[i] for i in rng.choice(len(cells), int(share * len(cells)), replace=False)}
            second.walls = first.walls ^ flips
            if second.solvable():
                break

    def live(keep):
        mind = Mind(Memory(), np.random.default_rng(seed + 1000))
        mind.live(first)
        if not keep:
            mind = Mind(Memory(), np.random.default_rng(seed + 1000), optimism=True)
        return mind.live(second)

    if not retry:
        return {"method": live(True), "baseline": live(False)}

    def keep_map(retry_after):
        mind = Mind(Memory(), np.random.default_rng(seed + 1000), retry_after=retry_after)
        mind.live(first)
        return mind.live(second)

    return {"method": keep_map(200), "baseline": keep_map(None)}


def neuroevolution(seed: int) -> dict:
    """Evolve the weights of a small network vs gradient descent on the same network,
    with the same number of passes over the data."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (200, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    xa = np.c_[x, np.ones(200)]

    def forward(w):
        hidden = np.tanh(xa[:100] @ w[:12].reshape(3, 4))
        return hidden, 1 / (1 + np.exp(-np.clip(hidden @ w[12:16] + w[16], -30, 30)))

    def test_accuracy(w):
        return float(((np.tanh(xa[100:] @ w[:12].reshape(3, 4)) @ w[12:16] + w[16] > 0)
                      == y[100:]).mean())

    def loss(w):
        return float(np.mean((forward(w)[1] - y[:100]) ** 2))

    pop = rng.normal(size=(20, 17))
    for _ in range(100):
        parents = pop[np.argsort([loss(w) for w in pop])[:5]]
        pop = np.r_[parents, parents[rng.integers(0, 5, 15)] + 0.3 * rng.normal(size=(15, 17))]
    evolved = min(pop, key=loss)
    w = rng.normal(size=17)
    for _ in range(2000):  # 20 candidates x 100 generations
        hidden, p = forward(w)
        error = (p - y[:100]) / 100
        back = np.outer(error, w[12:16]) * (1 - hidden ** 2)
        w = w - 2.0 * np.r_[(xa[:100].T @ back).ravel(), hidden.T @ error, error.sum()]
    return {"method": test_accuracy(evolved), "baseline": test_accuracy(w)}


def uncertainty(seed: int) -> dict:
    """Answer only the 70% most certain cases. Ensemble disagreement vs one model's confidence.
    Score = accuracy on the answered cases."""
    rng = np.random.default_rng(seed)
    true = rng.normal(size=10)

    def data(n):
        x = rng.normal(size=(n, 10))
        return x, (x @ true + rng.normal(size=n) > 0).astype(float)

    x, y = data(40)
    test_x, test_y = data(1000)

    def probability(w):
        return 1 / (1 + np.exp(-np.clip(test_x @ w, -30, 30)))

    single = probability(_train(x, y, np.zeros(10)))
    picks = [rng.integers(0, 40, 40) for _ in range(25)]
    ensemble = np.mean([probability(_train(x[i], y[i], np.zeros(10))) for i in picks], axis=0)

    def selective(p):
        keep = np.argsort(-np.abs(p - 0.5))[:700]
        return float(((p[keep] > 0.5) == test_y[keep]).mean())

    return {"method": selective(ensemble), "baseline": selective(single)}


def variational_quantum(seed: int) -> dict:
    """Trainable 2-qubit circuit (simulated) vs logistic regression with a product feature,
    on XOR-like data."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (200, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(float)

    def ry(t):
        t = np.broadcast_to(t, (len(x),))
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)

    def both(a, b):
        return np.einsum("nij,nkl->nikjl", a, b).reshape(len(x), 4, 4)

    cz = np.diag([1, 1, 1, -1.0])

    def output(theta):
        state = np.zeros((len(x), 4, 1))
        state[:, 0] = 1
        for layer in theta.reshape(3, 2):
            state = cz @ (both(ry(layer[0]), ry(layer[1])) @
                          (both(ry(np.pi * x[:, 0]), ry(np.pi * x[:, 1])) @ state))
        p = state[:, :, 0] ** 2
        return p[:, 0] - p[:, 1] - p[:, 2] + p[:, 3]  # ZZ expectation, in [-1, 1]

    target = 2 * y - 1

    def loss(theta):
        return float(np.mean((output(theta)[:100] - target[:100]) ** 2))

    best = None
    for _ in range(3):  # restarts
        theta = rng.uniform(-np.pi, np.pi, 6)
        for _ in range(60):
            grad = np.array([(loss(theta + d) - loss(theta - d)) / 2e-4 for d in np.eye(6) * 1e-4])
            theta -= 0.3 * grad
        if best is None or loss(theta) < loss(best):
            best = theta
    features = np.c_[x, x[:, 0] * x[:, 1], np.ones(200)]
    w = _train(features[:100], y[:100], np.zeros(4), epochs=500, lr=2.0)
    return {"method": float(((output(best)[100:] > 0) == y[100:]).mean()),
            "baseline": _accuracy(features[100:], y[100:], w)}


MORE = {
    "transfer_few_examples": transfer,
    "meta_learning_reptile": meta_learning,
    "changed_world_3pct": changing_world,
    "changed_world_10pct": partial(changing_world, share=0.10),
    "changed_world_new_maze": partial(changing_world, share=None),
    "retry_blocked_paths": partial(changing_world, share=0.10, retry=True),
    "neuroevolution": neuroevolution,
    "ensemble_uncertainty": uncertainty,
    "variational_quantum": variational_quantum,
}
