"""The learned guide: a small neural network that reads examples and predicts which operations are needed.

It is trained only on tasks the system generates for itself. The input measurements are chosen by hand.
"""
from __future__ import annotations

import numpy as np

from .dsl import OPS, stream, used_ops

NAMES = list(OPS)


def features(task):
    rows = []
    for x, y in task["shown"]:
        xs = x if isinstance(x, tuple) else (x,)
        ys = y if isinstance(y, tuple) else (int(y),)
        n, m = len(xs), len(ys)
        pairs = list(zip(xs, ys))
        rows.append([
            isinstance(x, tuple), isinstance(y, tuple), isinstance(y, bool),
            m == n, m < n, m > n, m == n - 1, m == 1, m == 0,
            set(ys) <= set(xs), list(ys) == sorted(ys), list(ys) == sorted(ys, reverse=True),
            all(v % 2 == 0 for v in ys), all(v % 2 != 0 for v in ys),
            all(v > 0 for v in ys), all(v < 0 for v in ys), all(v >= 0 for v in ys),
            len(set(ys)) == m,
            ys == xs[::-1], ys == tuple(sorted(xs)),
            bool(ys) and ys[0] in xs, bool(ys) and ys[0] == xs[0], bool(ys) and ys[0] == xs[-1],
            bool(pairs) and all(b == 2 * a for a, b in pairs), bool(pairs) and all(b == a + 1 for a, b in pairs),
            bool(pairs) and all(b == a * a for a, b in pairs), bool(pairs) and all(b == -a for a, b in pairs),
            np.tanh(sum(ys) / 30), np.tanh((sum(ys) - sum(xs)) / 30), np.tanh(m / 8), np.tanh(n / 8),
            np.tanh((max(ys) if ys else 0) / 20), bool(ys) and bool(xs) and max(ys) == max(xs),
            bool(ys) and bool(xs) and min(ys) == min(xs), m == 1 and ys[0] == n, m == 1 and ys[0] == sum(xs),
        ])
    return np.array(rows, float).mean(0)


class Guide:
    def __init__(self, weights=None):
        self.w = None if weights is None else [np.array(a) for a in weights]

    def train(self, seed=123, tasks=12000, epochs=30, hidden=64):
        data = stream(seed, tasks)
        X = np.array([features(t) for t in data])
        Y = np.zeros((len(data), len(NAMES)))
        for row, task in enumerate(data):
            for k, name in enumerate(NAMES):
                Y[row, k] = f"{name}(" in task["truth"]
        rng = np.random.default_rng(seed)
        w = [rng.normal(0, 0.1, (X.shape[1], hidden)), np.zeros(hidden),
             rng.normal(0, 0.1, (hidden, len(NAMES))), np.full(len(NAMES), -3.0)]
        m, v, step = [0 * a for a in w], [0 * a for a in w], 0
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), 128):
                batch = order[start:start + 128]
                h = np.tanh(X[batch] @ w[0] + w[1])
                p = 1 / (1 + np.exp(-(h @ w[2] + w[3])))
                dz = (p - Y[batch]) / len(batch)
                dh = (dz @ w[2].T) * (1 - h * h)
                grads = [X[batch].T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]
                step += 1
                for i, g in enumerate(grads):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    w[i] -= 0.01 * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        self.w = w
        return self

    def scores(self, task):
        h = np.tanh(features(task) @ self.w[0] + self.w[1])
        return 1 / (1 + np.exp(-(h @ self.w[2] + self.w[3])))

    def top(self, task, k):
        return [NAMES[i] for i in np.argsort(-self.scores(task))[:k]]


__all__ = ["Guide", "features", "used_ops"]
