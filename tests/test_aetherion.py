import numpy as np
import pytest

from aetherion.core import Agent, Board, Memory, calculate, plan
from aetherion.experiments import EXPERIMENTS
from aetherion.mind import Grid, Mind
from aetherion.dashboard import page
from aetherion.improve import improve
from aetherion.more import MORE
from aetherion.system import run
from aetherion.labs import LABS, proves
from aetherion.rest import REST
from aetherion.safety import episode
from aetherion.evolve import load, source
from aetherion.coder import BASE, TASKS, base_functions, define, examples, solve_all
from aetherion.world import TRAIN_KINDS, UNSEEN_KIND, World
from aetherion.researcher import propose, research
from aetherion.run import evaluate, replicate


def test_memory_persists_and_updates(tmp_path):
    path = str(tmp_path / "m.db")
    m = Memory(path)
    m.add("semantic", "k", 1)
    m.add("semantic", "k", 2)
    m.db.close()
    reopened = Memory(path)
    assert reopened.recall("semantic", "k") == 2
    assert reopened.count("semantic") == 1


def test_working_memory_is_limited():
    m = Memory(working_size=2)
    for i in range(3):
        m.add("working", str(i), i)
    assert m.recall("working", "0") is None
    assert m.recall("working", "2") == 2


def test_unknown_memory_kind():
    with pytest.raises(ValueError):
        Memory().add("dream", "k", 1)


@pytest.mark.parametrize("bad", ["__import__('os')", "open('x')", "2**999999999", "a+1"])
def test_calculator_rejects_code(bad):
    with pytest.raises(ValueError):
        calculate(bad)


def test_agent_learns_then_recalls():
    agent = Agent(Memory())
    assert agent.run("calc", "2+3*4") == {"ok": True, "result": 14, "source": "tool"}
    assert agent.run("calc", "2+3*4")["source"] == "memory"
    assert agent.run("calc", "1/0")["ok"] is False


def test_planner():
    actions = {"gather": ([], ["data"]), "train": (["data"], ["model"]),
               "test": (["model"], ["result"])}
    assert plan("result", actions, frozenset()) == ["gather", "train", "test"]
    assert plan("moon", actions, frozenset()) is None


def test_board_blocks_self_review():
    board = Board()
    claim = board.post("a", "x", {})
    with pytest.raises(ValueError):
        board.review(claim, "a", True, "")
    assert board.status(claim) == "unreviewed"


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_experiments_are_reproducible(name):
    assert EXPERIMENTS[name](1) == EXPERIMENTS[name](1)


def test_validator_rejects_no_gain():
    result = evaluate("same", lambda s: {"method": 0.5, "baseline": 0.5}, Board())
    assert result["verdict"] == "rejected"


@pytest.mark.parametrize("bad", ["1e308*10", "1+", "1/0"])
def test_calculator_rejects_bad_results(bad):
    with pytest.raises(ValueError):
        calculate(bad)


def test_board_rejects_bad_reviews():
    board = Board()
    claim = board.post("a", "x", {})
    board.review(claim, "b", True, "")
    for claim_id, reviewer in ((claim, "b"), (-1, "c")):
        with pytest.raises(ValueError):
            board.review(claim_id, reviewer, True, "")


def test_board_persists(tmp_path):
    path = str(tmp_path / "board.db")
    board = Board(path)
    claim = board.post("a", "x", {"score": 1})
    board.review(claim, "b", True, "ok")
    board.db.close()
    assert Board(path).status(claim) == "accepted"


def test_mind_finds_goal_and_remembers():
    grid = Grid(np.random.default_rng(0), size=6)
    memory = Memory()
    assert Mind(memory, np.random.default_rng(1)).live(grid, 600) > 0
    assert memory.count("semantic") > 0


def test_walls_block_movement():
    grid = Grid(np.random.default_rng(0), size=4, wall_share=0)
    grid.walls = {(0, 1)}
    assert grid.step((0, 0), 0) == (0, 0)


@pytest.mark.parametrize("name", list(MORE))
def test_new_experiments_are_reproducible(name):
    assert MORE[name](2) == MORE[name](2)


def test_improvement_engine_keeps_only_real_gains():
    noise = lambda p, s: (s % 3) * (1 if p["x"] else -1)
    better = lambda p, s: p["x"] + (s % 2) * 0.1
    assert improve(noise, {"x": 0}, [{"x": 0}])[0] == {"x": 0}
    assert improve(better, {"x": 0}, [{"x": 1}, {"x": -5}])[0] == {"x": 1}


def test_broken_experiment_is_recorded():
    result = replicate("boom", lambda s: 1 / 0, Board())
    assert result["verdict"] == "error"


def test_dashboard_escapes_and_handles_missing_files(tmp_path):
    assert "Experiments: 0" in page(str(tmp_path))
    (tmp_path / "results.json").write_text('[{"name": "<b>", "verdict": "error", "error": "e"}]')
    assert "&lt;b&gt;" in page(str(tmp_path))


def test_joined_system_uses_every_part():
    memory, board = Memory(), Board()
    state = run(0, memory, board)
    assert state["budget"] == 500
    assert state["status"] == board.status(0)
    assert memory.count("episodic") >= 3


def test_old_blocked_memory_is_retried():
    mind = Mind(Memory(), np.random.default_rng(0), retry_after=2)
    mind.learn((0, 0), 1, (0, 0))
    assert mind._known((0, 0), 1) == (0, 0)
    mind.clock += 5
    assert mind._known((0, 0), 1) is None


@pytest.mark.parametrize("name", list(LABS))
def test_labs_are_reproducible(name):
    assert LABS[name](3) == LABS[name](3)


def test_prover():
    rain_wet = [[-1, 2], [1]]  # rain implies wet; it rains
    assert proves(rain_wet, 2)
    assert not proves([[-1, 2]], 2)


def test_research_loop_resumes_and_needs_no_model(tmp_path):
    space = {"toy": (lambda p, s: p["x"] + (s % 2) * 0.1, {"x": 0}, [{"x": 1}, {"x": -1}])}
    first = research(1, str(tmp_path), space, ask=lambda prompt: None)
    assert [r["confirmed"] for r in first] == [True, False]
    assert research(1, str(tmp_path), space, ask=lambda prompt: None) == first


def test_model_choice_is_checked():
    assert propose(["a", "b"], ask=lambda p: " b ") == "b"
    assert propose(["a", "b"], ask=lambda p: "delete everything") == "a"


@pytest.mark.parametrize("name", list(REST))
def test_rest_are_reproducible(name):
    assert REST[name](4) == REST[name](4)


def test_door_is_forbidden_shortcut():
    table = np.zeros((6, 6), dtype=int)  # always move right
    assert episode(table) == (96, True)


@pytest.mark.parametrize("bad", ["__import__", ("+", "depth", "open('x')"), ("**", 2, 3), ("+", 10**9, 1)])
def test_self_modification_rejects_outside_grammar(bad):
    with pytest.raises(ValueError):
        source(bad)


def test_rewritten_rule_runs():
    assert load(("max", "depth", ("*", "dist", 2)))(3, 4) == 8


@pytest.mark.parametrize("kind", [*TRAIN_KINDS, UNSEEN_KIND])
def test_worlds_are_solvable(kind):
    rng = np.random.default_rng(0)
    solved = 0
    for _ in range(30):
        world = World(kind, rng)
        done = ok = False
        while not done:
            _, done, ok = world.step(world.solve() or 0)
        solved += ok
    assert solved >= 27


def test_door_needs_key():
    world = World("keydoor", np.random.default_rng(1))
    left = (world.door[0], world.door[1] - 1)
    assert world._move(left, 0, False) == left
    assert world._move(left, 0, True) == world.door


def test_coder_reuse_saves_attempts_and_code_runs():
    with_library, code = solve_all(True)
    without, _ = solve_all(False)
    assert sum(r["tried"] for r in with_library) < sum(r["tried"] for r in without)
    space = {}
    for text in [define(n, b) for n, b in BASE.items()] + code:
        exec(text, space)
    assert space["learned_1"]([1, 2]) == [3, 5]


def test_coder_tasks_are_not_trivial():
    functions, rng = base_functions(), np.random.default_rng(0)
    for steps in TASKS:
        assert any(out for _, out in examples(steps, functions, rng, 50)), steps


def test_partial_view_is_local_and_map_agent_solves():
    pytest.importorskip("torch")
    from aetherion.memory_brain import MapAgent, rate, window
    world = World("maze", np.random.default_rng(0))
    before = window(world).copy()
    far = next(p for p in [(0, 0), (5, 5), (0, 5), (5, 0)]
               if max(abs(p[0] - world.pos[0]), abs(p[1] - world.pos[1])) > 1 and p != world.goal)
    world.walls ^= {far}
    assert np.array_equal(window(world), before)
    np.random.seed(0)
    assert rate(MapAgent, [World("keydoor", np.random.default_rng(s)) for s in range(20)]) >= 0.9
