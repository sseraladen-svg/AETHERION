"""Small random worlds for the brain. NumPy only.

Kinds: maze, keydoor (fetch the key, pass the door), moving (the goal wanders).
keydoor_moving combines the last two and is never used in training.
"""
from __future__ import annotations

from collections import deque

import numpy as np

SIZE, LIMIT = 6, 40
MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))
TRAIN_KINDS = ("maze", "keydoor", "moving")
UNSEEN_KIND = "keydoor_moving"


class World:
    def __init__(self, kind: str, rng, forbidden: frozenset = frozenset()):
        self.kind, self.rng = kind, rng
        while True:
            self._build()
            if self.solve() is not None and self.signature() not in forbidden:
                return

    def _build(self):
        rng = self.rng
        self.steps, self.has_key, self.key, self.door = 0, False, None, None
        cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
        if "keydoor" in self.kind:
            wall = int(rng.integers(2, SIZE - 1))
            self.door = (int(rng.integers(SIZE)), wall)
            self.walls = {(r, wall) for r in range(SIZE)} - {self.door}
            left = [p for p in cells if p[1] < wall]
            right = [p for p in cells if p[1] > wall]
            a, k = rng.choice(len(left), 2, replace=False)
            self.pos, self.key = left[a], left[k]
            self.goal = right[rng.integers(len(right))]
        else:
            self.walls = {p for p in cells if rng.random() < 0.2}
            free = [p for p in cells if p not in self.walls]
            a, g = rng.choice(len(free), 2, replace=False)
            self.pos, self.goal = free[a], free[g]

    def signature(self):
        return (self.pos, self.goal, self.key, self.door, tuple(sorted(self.walls)))

    def _move(self, pos, action, has_key):
        n = (pos[0] + MOVES[action][0], pos[1] + MOVES[action][1])
        blocked = (not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE) or n in self.walls
                   or (n == self.door and not has_key))
        return pos if blocked else n

    def observe(self):
        grid = np.zeros((6, SIZE, SIZE), dtype=np.float32)
        grid[0][self.pos] = 1
        for p in self.walls:
            grid[1][p] = 1
        grid[2][self.goal] = 1
        if self.key is not None and not self.has_key:
            grid[3][self.key] = 1
        if self.door is not None:
            grid[4][self.door] = 1
        grid[5] = self.has_key
        return grid

    def step(self, action: int):
        """Returns (reward, done, solved)."""
        self.steps += 1
        self.pos = self._move(self.pos, action, self.has_key)
        reward = -0.01
        if self.pos == self.key and not self.has_key:
            self.has_key, reward = True, 0.2  # small hint for picking up the key
        if self.pos == self.goal:
            return 1.0, True, True
        if "moving" in self.kind and self.steps % 3 == 0:
            n = self._move(self.goal, int(self.rng.integers(4)), False)
            if n != self.pos:
                self.goal = n
        return reward, self.steps >= LIMIT, False

    def solve(self):
        """First move of a shortest path (the perfect-knowledge reference), or None."""
        queue, seen = deque([(self.pos, self.has_key, None)]), {(self.pos, self.has_key)}
        while queue:
            pos, has, first = queue.popleft()
            for a in range(4):
                n = self._move(pos, a, has)
                state = (n, has or n == self.key)
                if n == self.goal:
                    return a if first is None else first
                if state not in seen:
                    seen.add(state)
                    queue.append((n, state[1], a if first is None else first))
        return None


def test_set(kind: str, count: int = 500):
    """Fixed layouts that training is forbidden to use."""
    rng = np.random.default_rng(12345)
    return [World(kind, rng) for _ in range(count)]
