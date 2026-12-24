"""The brain sees only the 3x3 cells around it and keeps a recurrent memory (GRU). Trained with PPO.

The same network with memory switched off is the control.

Usage: python -m aetherion.memory_brain train [minutes] [on|off]
       python -m aetherion.memory_brain test
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .world import MOVES, SIZE, TRAIN_KINDS, UNSEEN_KIND, World, test_set

ROOT = Path(__file__).parent.parent
STEPS, INPUTS, HIDDEN = 60, 9 * 4 + 1 + 4, 128


def window(world):
    """What can be seen: for each of the 3x3 cells, wall or edge / goal / key / closed door."""
    view = np.zeros((4, 3, 3), np.float32)
    for i in range(3):
        for j in range(3):
            p = (world.pos[0] + i - 1, world.pos[1] + j - 1)
            view[0, i, j] = not (0 <= p[0] < SIZE and 0 <= p[1] < SIZE) or p in world.walls
            view[1, i, j] = p == world.goal
            view[2, i, j] = p == world.key and not world.has_key
            view[3, i, j] = p == world.door
    return view


def observe(world, last_action):
    previous = np.zeros(4, np.float32)
    if last_action is not None:
        previous[last_action] = 1
    return np.concatenate([window(world).ravel(), [world.has_key], previous]).astype(np.float32)


def act_in(world, action):
    """World.step with a longer time limit, since exploring takes longer."""
    reward, done, solved = world.step(action)
    return reward, solved or world.steps >= STEPS, solved


class MemoryBrain(nn.Module):
    def __init__(self, memory: bool = True):
        super().__init__()
        self.memory = memory
        self.see = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.ReLU())
        self.remember = nn.GRUCell(HIDDEN, HIDDEN)
        self.policy, self.value = nn.Linear(HIDDEN, 4), nn.Linear(HIDDEN, 1)

    def forward(self, obs, hidden):
        if not self.memory:
            hidden = torch.zeros_like(hidden)
        hidden = self.remember(self.see(obs), hidden)
        return self.policy(hidden), self.value(hidden).squeeze(-1), hidden


def path_for(memory: bool) -> Path:
    return ROOT / "models" / ("memory.pt" if memory else "no_memory.pt")


def train(minutes: float, memory: bool = True, envs: int = 256, horizon: int = 32, seed: int = 0):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    forbidden = frozenset(w.signature() for k in TRAIN_KINDS for w in test_set(k))
    new = lambda i: World(TRAIN_KINDS[i % len(TRAIN_KINDS)], rng, forbidden)
    worlds = [new(i) for i in range(envs)]
    brain = MemoryBrain(memory)
    optimiser = torch.optim.Adam(brain.parameters(), lr=2e-3)
    obs = torch.from_numpy(np.stack([observe(w, None) for w in worlds]))
    hidden = torch.zeros(envs, HIDDEN)
    recent: deque = deque(maxlen=3000)
    started, update, history = time.time(), 0, []
    path_for(memory).parent.mkdir(exist_ok=True)
    name = "memory" if memory else "no_memory"
    while time.time() - started < 60 * minutes:
        start_hidden = hidden.clone()
        O = torch.zeros(horizon, envs, INPUTS)
        A, P, V, R, D = (torch.zeros(horizon, envs) for _ in range(5))
        for t in range(horizon):
            with torch.no_grad():
                logits, value, hidden = brain(obs, hidden)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            O[t], A[t], V[t], P[t] = obs, action, value, dist.log_prob(action)
            following = np.empty((envs, INPUTS), np.float32)
            for i, (w, a) in enumerate(zip(worlds, action.tolist())):
                reward, done, solved = act_in(w, a)
                R[t, i], D[t, i] = reward, float(done)
                if done:
                    recent.append(solved)
                    worlds[i], a = new(i), None
                following[i] = observe(worlds[i], a)
            obs = torch.from_numpy(following)
            hidden = hidden * (1 - D[t])[:, None]
        with torch.no_grad():
            last = brain(obs, hidden)[1]
        advantage, gae = torch.zeros_like(R), torch.zeros(envs)
        for t in reversed(range(horizon)):
            after = last if t == horizon - 1 else V[t + 1]
            gae = R[t] + 0.99 * after * (1 - D[t]) - V[t] + 0.99 * 0.95 * (1 - D[t]) * gae
            advantage[t] = gae
        returns = advantage + V
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        for _ in range(3):
            for batch in torch.randperm(envs).split(64):  # whole sequences, so memory can learn
                h, logits, values = start_hidden[batch], [], []
                for t in range(horizon):
                    logit, value, h = brain(O[t, batch], h)
                    h = h * (1 - D[t, batch])[:, None]
                    logits.append(logit)
                    values.append(value)
                dist = torch.distributions.Categorical(logits=torch.stack(logits))
                ratio = torch.exp(dist.log_prob(A[:, batch]) - P[:, batch])
                adv = advantage[:, batch]
                actor = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                critic = (torch.stack(values) - returns[:, batch]).pow(2).mean()
                loss = actor + 0.5 * critic - 0.01 * dist.entropy().mean()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
                optimiser.step()
        update += 1
        if update % 10 == 0:
            history.append({"steps": update * envs * horizon, "minutes": round((time.time() - started) / 60, 1),
                            "solved": round(float(np.mean(recent)), 3)})
            print(history[-1], flush=True)
            torch.save(brain.state_dict(), path_for(memory))
            (ROOT / "docs" / f"{name}_training.json").write_text(json.dumps(history), encoding="utf-8")
    torch.save(brain.state_dict(), path_for(memory))


class MapAgent:
    """Strong hand-written opponent: draws a map, goes to the key or goal, else explores."""

    def __init__(self):
        self.seen: dict = {}

    def __call__(self, w):
        for i in range(-1, 2):
            for j in range(-1, 2):
                p = (w.pos[0] + i, w.pos[1] + j)
                if 0 <= p[0] < SIZE and 0 <= p[1] < SIZE:
                    what = ("wall" if p in w.walls else "goal" if p == w.goal else
                            "key" if p == w.key and not w.has_key else
                            "door" if p == w.door else "free")
                    self.seen[p] = what
        targets = []
        if not w.has_key and "key" in self.seen.values():
            targets.append(lambda p: self.seen.get(p) == "key")
        targets.append(lambda p: self.seen.get(p) == "goal")
        targets.append(lambda p: p not in self.seen)
        for wanted in targets:
            queue, visited = deque([(w.pos, None)]), {w.pos}
            while queue:
                pos, first = queue.popleft()
                for a, (dr, dc) in enumerate(MOVES):
                    n = (pos[0] + dr, pos[1] + dc)
                    if n in visited or not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE):
                        continue
                    if self.seen.get(n) == "wall" or (self.seen.get(n) == "door" and not w.has_key):
                        continue
                    visited.add(n)
                    move = a if first is None else first
                    if wanted(n):
                        return move
                    if n in self.seen:
                        queue.append((n, move))
        self.seen = {}  # everything explored and no target (it moved): look again
        return int(np.random.randint(4))


def rate(make_agent, worlds) -> float:
    solved = 0
    for w in worlds:
        agent, done, ok = make_agent(), False, False
        while not done:
            _, done, ok = act_in(w, agent(w))
        solved += ok
    return solved / len(worlds)


def learned_agent(memory: bool):
    brain = MemoryBrain(memory)
    brain.load_state_dict(torch.load(path_for(memory), weights_only=True))
    brain.eval()

    def make():
        state = {"hidden": torch.zeros(1, HIDDEN), "last": None}

        def act(w):
            with torch.no_grad():
                obs = torch.from_numpy(observe(w, state["last"]))[None]
                logits, _, state["hidden"] = brain(obs, state["hidden"])
            state["last"] = int(torch.distributions.Categorical(logits=logits).sample())
            return state["last"]

        return act

    return make


def test() -> dict:
    torch.manual_seed(1)
    np.random.seed(2)
    rng = np.random.default_rng(3)
    agents = {"with memory": learned_agent(True), "without memory": learned_agent(False),
              "map-drawing agent": MapAgent, "random": lambda: (lambda w: int(rng.integers(4)))}
    kinds = (*TRAIN_KINDS, UNSEEN_KIND)
    table = {k: {n: rate(make, test_set(k)) for n, make in agents.items()} for k in kinds}
    lines = ["# Partial view test", "",
             f"Sees only 3x3 cells. 500 unused worlds per kind, {STEPS} steps each.", "",
             "| World | " + " | ".join(agents) + " |", "|---" * (len(agents) + 1) + "|"]
    for kind, row in table.items():
        name = kind + (" (never trained)" if kind == UNSEEN_KIND else "")
        lines.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in row.values()) + " |")
    (ROOT / "docs" / "memory_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return table


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test()
    else:
        train(float(sys.argv[2]) if len(sys.argv) > 2 else 30, sys.argv[3:4] != ["off"])
