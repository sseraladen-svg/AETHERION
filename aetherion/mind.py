"""One loop: act in a grid, store what happened in Memory, plan with it, explore what is unknown."""
from __future__ import annotations

from collections import deque

import numpy as np

from .core import Memory

MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))


class Grid:
    """size x size grid with random walls. Start (0,0) can always reach the goal."""

    def __init__(self, rng, size: int = 10, wall_share: float = 0.25):
        self.size, self.goal = size, (size - 1, size - 1)
        while True:
            self.walls = {(r, c) for r in range(size) for c in range(size)
                          if rng.random() < wall_share} - {(0, 0), self.goal}
            if self.solvable():
                return

    def solvable(self) -> bool:
        seen, queue = {(0, 0)}, deque([(0, 0)])
        while queue:
            s = queue.popleft()
            for a in range(4):
                n = self.step(s, a)
                if n not in seen:
                    seen.add(n)
                    queue.append(n)
        return self.goal in seen

    def step(self, s, a):
        n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
        inside = 0 <= n[0] < self.size and 0 <= n[1] < self.size
        return n if inside and n not in self.walls else s


class Mind:
    def __init__(self, memory: Memory, rng, curious: bool = True, optimism: bool = False,
                 retry_after: int | None = None):
        self.memory, self.rng, self.curious = memory, rng, curious
        self.tries: dict = {}
        self.optimism = optimism
        self.retry_after, self.clock, self.blocked_at = retry_after, 0, {}

    def _known(self, s, a):
        value = self.memory.recall("semantic", f"{s[0]},{s[1]},{a}")
        if value is None:
            return None
        if (self.retry_after and tuple(value) == s
                and self.clock - self.blocked_at.get((s, a), 0) > self.retry_after):
            return None  # an old "blocked" memory is treated as unknown again
        return tuple(value)

    def _search(self, start, found):
        """First action of the shortest known route to a (state, action) where found() is true."""
        queue, seen = deque([(start, None)]), {start}
        while queue:
            s, first = queue.popleft()
            for a in range(4):
                n = self._known(s, a)
                move = a if first is None else first
                if found(s, a, n):
                    return move
                if n is not None and n not in seen:
                    seen.add(n)
                    queue.append((n, move))
        return None

    def act(self, s, goal) -> int:
        a = self._search(s, lambda s_, a_, n: n == goal)
        if a is None and self.optimism:  # head for untried moves nearest the goal first
            a = self._toward_frontier(s, goal)
        if a is None and self.curious:  # no known route: go try something untried
            a = self._search(s, lambda s_, a_, n: n is None)
        if a is None:  # least-tried action here, ties broken at random
            counts = [self.tries.get((s, a_), 0) for a_ in range(4)]
            a = int(self.rng.choice([i for i in range(4) if counts[i] == min(counts)]))
        self.tries[(s, a)] = self.tries.get((s, a), 0) + 1
        return a

    def _toward_frontier(self, start, goal):
        """A*-like: pick the untried move with the lowest (steps + distance to goal)."""
        best, queue, seen = None, deque([(start, None, 0)]), {start}
        while queue:
            s, first, depth = queue.popleft()
            for a in range(4):
                n = self._known(s, a)
                move = a if first is None else first
                if n is None:
                    guess = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
                    cost = depth + abs(goal[0] - guess[0]) + abs(goal[1] - guess[1])
                    if best is None or cost < best[0]:
                        best = (cost, move)
                elif n not in seen:
                    seen.add(n)
                    queue.append((n, move, depth + 1))
        return None if best is None else best[1]

    def learn(self, s, a, n) -> None:
        self.clock += 1
        if n == s:
            self.blocked_at[(s, a)] = self.clock
        self.memory.add("semantic", f"{s[0]},{s[1]},{a}", list(n))

    def live(self, grid: Grid, budget: int = 1000) -> int:
        """Return how many times the goal was reached within the step budget."""
        s, reached = (0, 0), 0
        for _ in range(budget):
            a = self.act(s, grid.goal)
            n = grid.step(s, a)
            self.learn(s, a, n)
            s = n
            if s == grid.goal:
                s, reached = (0, 0), reached + 1
        return reached


class Visit(Mind):
    """Count-based explorer: known route to goal, else the move leading to the least-visited cell."""

    def act(self, s, goal) -> int:
        a = self._search(s, lambda s_, a_, n: n == goal)
        if a is None:
            def visits(a_):
                n = self._known(s, a_)
                return -1 if n is None else self.tries.get(n, 0)

            counts = [visits(a_) for a_ in range(4)]
            a = int(self.rng.choice([i for i in range(4) if counts[i] == min(counts)]))
        self.tries[s] = self.tries.get(s, 0) + 1
        return a
