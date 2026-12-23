"""A learned agent: one neural network trained by trial and error (PPO). No movement rules.

It has three heads: what to do (policy), how good things look (value) and what will be seen
next (world model). The world model shapes what the network learns; it is not used to plan yet.

Usage: python -m aetherion.brain train [minutes]
       python -m aetherion.brain test
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .world import SIZE, TRAIN_KINDS, UNSEEN_KIND, World, test_set

ROOT = Path(__file__).parent.parent
WEIGHTS = ROOT / "models" / "brain.pt"


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.see = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * SIZE * SIZE, 256), nn.ReLU())
        self.policy, self.value = nn.Linear(256, 4), nn.Linear(256, 1)
        self.predict = nn.Linear(256 + 4, SIZE * SIZE)  # where will I be next?

    def forward(self, obs):
        h = self.see(obs)
        return self.policy(h), self.value(h).squeeze(-1), h


def train(minutes: float = 30, envs: int = 128, horizon: int = 32, seed: int = 0) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    forbidden = frozenset(w.signature() for k in TRAIN_KINDS for w in test_set(k))
    new = lambda i: World(TRAIN_KINDS[i % len(TRAIN_KINDS)], rng, forbidden)
    worlds = [new(i) for i in range(envs)]
    obs = np.stack([w.observe() for w in worlds])
    brain = Brain()
    optimiser = torch.optim.Adam(brain.parameters(), lr=7e-4)
    recent = {k: [] for k in TRAIN_KINDS}
    started, update, history = time.time(), 0, []
    WEIGHTS.parent.mkdir(exist_ok=True)
    while time.time() - started < 60 * minutes:
        O = np.zeros((horizon, envs, 6, SIZE, SIZE), np.float32)
        A, R, D = (np.zeros((horizon, envs), t) for t in (np.int64, np.float32, np.float32))
        V, P, NEXT = np.zeros((horizon, envs), np.float32), np.zeros((horizon, envs), np.float32), np.zeros((horizon, envs), np.int64)
        for t in range(horizon):
            with torch.no_grad():
                logits, value, _ = brain(torch.from_numpy(obs))
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            O[t], A[t], V[t], P[t] = obs, action.numpy(), value.numpy(), dist.log_prob(action).numpy()
            for i, w in enumerate(worlds):
                R[t, i], done, solved = w.step(int(A[t, i]))
                NEXT[t, i] = w.pos[0] * SIZE + w.pos[1]
                D[t, i] = done
                if done:
                    recent[w.kind] = (recent[w.kind] + [solved])[-500:]
                    worlds[i] = new(i)
                obs[i] = worlds[i].observe()
        with torch.no_grad():
            last = brain(torch.from_numpy(obs))[1].numpy()
        advantage, gae = np.zeros_like(R), 0.0
        for t in reversed(range(horizon)):
            following = last if t == horizon - 1 else V[t + 1]
            delta = R[t] + 0.99 * following * (1 - D[t]) - V[t]
            gae = delta + 0.99 * 0.95 * (1 - D[t]) * gae
            advantage[t] = gae
        flat = lambda a: torch.from_numpy(a.reshape(horizon * envs, *a.shape[2:]))
        data = [flat(x) for x in (O, A, P, advantage, advantage + V, NEXT)]
        for _ in range(3):
            for batch in torch.randperm(horizon * envs).split(512):
                o, a, p, adv, ret, nxt = (x[batch] for x in data)
                logits, value, h = brain(o)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(a) - p)
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                actor = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                world = nn.functional.cross_entropy(
                    brain.predict(torch.cat([h, nn.functional.one_hot(a, 4).float()], 1)), nxt)
                loss = actor + 0.5 * (value - ret).pow(2).mean() - 0.01 * dist.entropy().mean() + 0.1 * world
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
                optimiser.step()
        update += 1
        if update % 10 == 0:
            rates = {k: round(float(np.mean(v)), 3) if v else 0.0 for k, v in recent.items()}
            history.append({"steps": update * envs * horizon, "minutes": round((time.time() - started) / 60, 1),
                            "solved": rates, "world_model_loss": round(float(world.detach()), 3)})
            print(history[-1], flush=True)
            torch.save(brain.state_dict(), WEIGHTS)
            (ROOT / "docs" / "brain_training.json").write_text(json.dumps(history), encoding="utf-8")
    torch.save(brain.state_dict(), WEIGHTS)


def solve_rate(choose, worlds) -> float:
    solved = 0
    for w in worlds:
        done = ok = False
        while not done:
            _, done, ok = w.step(choose(w))
        solved += ok
    return solved / len(worlds)


def simple_agent():
    """Hand-written opponent: head for the key then the goal, preferring cells not yet visited."""
    visits: dict = {}

    def choose(w):
        seen = visits.setdefault(id(w), {})
        seen[w.pos] = seen.get(w.pos, 0) + 1
        target = w.key if w.key is not None and not w.has_key else w.goal

        def rank(a):
            n = w._move(w.pos, a, w.has_key)
            return (n == w.pos, seen.get(n, 0), abs(n[0] - target[0]) + abs(n[1] - target[1]))

        return min(range(4), key=rank)

    return choose


def test() -> dict:
    brain = Brain()
    brain.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    brain.eval()

    def learned(w):
        with torch.no_grad():
            logits = brain(torch.from_numpy(w.observe())[None])[0]
        return int(torch.distributions.Categorical(logits=logits).sample())

    torch.manual_seed(1)
    rng = np.random.default_rng(2)
    table = {}
    for kind in (*TRAIN_KINDS, UNSEEN_KIND):
        table[kind] = {"brain": solve_rate(learned, test_set(kind)),
                       "random": solve_rate(lambda w: int(rng.integers(4)), test_set(kind)),
                       "simple": solve_rate(simple_agent(), test_set(kind)),
                       "perfect_knowledge": solve_rate(lambda w: w.solve() or 0, test_set(kind))}
    lines = ["# Brain test", "", "500 worlds per kind that training was not allowed to use.", "",
             "| World | Brain | Random moves | Hand-written agent | Perfect-knowledge solver |",
             "|---|---|---|---|---|"]
    for kind, r in table.items():
        name = kind + (" (never trained)" if kind == UNSEEN_KIND else "")
        lines.append(f"| {name} | {r['brain']:.1%} | {r['random']:.1%} | {r['simple']:.1%} | {r['perfect_knowledge']:.1%} |")
    (ROOT / "docs" / "brain_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return table


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test()
    else:
        train(float(sys.argv[2]) if len(sys.argv) > 2 else 30)
