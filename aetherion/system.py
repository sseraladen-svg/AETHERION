"""Joins the parts: planner orders the steps, agent and maze loop share one memory,
the result is posted to the board and checked by a different role.

Usage: python -m aetherion.system
"""
from __future__ import annotations

import numpy as np

from .core import Agent, Board, Memory, plan
from .mind import Grid, Mind

ACTIONS = {
    "work_out_budget": ([], ["budget"]),
    "explore_maze": (["budget"], ["score"]),
    "check_result": (["score"], ["checked"]),
}


def run(seed: int = 0, memory: Memory | None = None, board: Board | None = None) -> dict:
    memory, board = memory or Memory(), board or Board()
    state: dict = {}
    for step in plan("checked", ACTIONS, frozenset()):
        if step == "work_out_budget":
            state["budget"] = int(Agent(memory).run("calc", "10 * 10 * 5")["result"])
        elif step == "explore_maze":
            grid = Grid(np.random.default_rng(seed))
            mind = Mind(memory, np.random.default_rng(seed + 1))
            state["goals"] = mind.live(grid, state["budget"])
        else:
            claim = board.post("explorer", "goal was reached", {"goals": state["goals"]})
            board.review(claim, "checker", state["goals"] > 0, f"{state['goals']} goals")
            state["status"] = board.status(claim)
        memory.add("episodic", step, state)
    return state


if __name__ == "__main__":
    print(run())
