import json
import shutil

from aetherion.agi import bench, generations, solver
from aetherion.agi.agent import Agent
from aetherion.agi.config import Config
from aetherion.agi.goals import Goals
from aetherion.agi.live import exam, live
from aetherion.agi.memory import Memory
from aetherion.agi.skills import Skills
from aetherion.agi.tools import Tools
from aetherion.agi.world import WorldModel


class Stand:
    """Answers each kind of request the loop makes. No intelligence: it only exercises the wiring."""
    tool_mode = "native"
    tokens = 0
    reject = 0

    def chat(self, messages, tools=()):
        system, calls, content = messages[0]["content"], [], "done"
        if system.startswith("Invent"):
            content = json.dumps({"name": "hello", "prompt": "write hi to a.txt", "files": {},
                                  "check": "assert open('a.txt').read()=='hi'", "solution": {"a.txt": "hi"}})
        elif system.startswith("Break"):
            content = '{"goals": ["first step", "second step"]}'
        elif system.startswith("Classify"):
            content = '{"category": "code", "confidence": 0.8}'
        elif system.startswith("You are a strict"):
            ok = self.reject <= 0
            self.reject -= 1
            content = json.dumps({"ok": ok, "problem": "" if ok else "no"})
        elif system.startswith("From this run"):
            content = '{"lesson": ""}'
        elif system.startswith("A task was just"):
            content = json.dumps({"name": "say_hi", "description": "write hi", "code": "def hi():\n    return 'hi'\n",
                                  "test": "from say_hi import hi\nassert hi()=='hi'"})
        elif tools and messages[-1]["role"] != "tool":
            calls, content = [{"id": "1", "name": "write_file", "args": {"path": "a.txt", "content": "hi"}}], ""
        return {"content": content, "calls": calls, "message": {"role": "assistant", "content": content}}


def config(tmp_path, **changes):
    c = Config()
    c.agent.data, c.agent.approval = str(tmp_path / "data"), "auto"
    for key, value in changes.items():
        setattr(c.agent, key, value)
    return c


def test_loop_works_goals_then_invents_practice_and_learns_a_skill(tmp_path):
    c, said = config(tmp_path), []
    memory = Memory(c.agent.data)
    Goals(memory).add_mission("greet", Agent(Stand(), c).ask_json)
    memory.db.close()
    live(Stand(), c, cycles=3, work=tmp_path / "work", say=said.append, pause=0)
    memory = Memory(c.agent.data)
    assert [g["status"] for g in Goals(memory).all()] == ["done", "done"]
    assert memory.all("practice")[0]["data"]["passed"]
    assert memory.all("skill")[0]["key"] == "say_hi"
    assert (tmp_path / "data" / "training.jsonl").exists()


def test_skill_with_a_failing_test_is_not_kept(tmp_path):
    c = config(tmp_path)
    memory = Memory(c.agent.data)
    assert not Skills(memory, c.agent).add("broken", "x", "def f():\n    return 1\n", "from broken import f\nassert f()==2")
    assert memory.all("skill") == []


def test_practice_task_that_passes_without_work_is_refused(tmp_path):
    goals = Goals(Memory(tmp_path))
    bad = {"name": "n", "prompt": "p", "files": {}, "check": "pass", "solution": {"a": "b"}}
    assert goals.invent(lambda *a: bad, True) is None
    assert goals.invent(lambda *a: {**bad, "files": {"../x": "y"}}, True) is None


def test_world_model_scores_predictions(tmp_path):
    c = config(tmp_path)
    world = WorldModel(Memory(c.agent.data))
    tools = Tools(tmp_path, world.memory, c.agent, world=world)
    assert "SURPRISE" in tools.run("run_command", {"command": "exit 1", "expect": "success"})
    tools.run("run_command", {"command": "exit 0", "expect": "success"})
    assert world.accuracy() == (0.5, 2)


def test_rejected_attempt_is_replaced_and_original_is_backed_up(tmp_path):
    c = config(tmp_path, attempts=1)
    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "keep.txt").write_text("k")
    model = Stand()
    model.reject = 1
    outcome = solver.solve(Agent(model, c), "write hi", folder)
    assert outcome.reviewed and (folder / "a.txt").read_text() == "hi" and (folder / "keep.txt").exists()
    assert list((tmp_path / "data" / "backups").iterdir())


def test_exam_leaves_memory_unchanged(tmp_path):
    c = config(tmp_path)
    memory = Memory(c.agent.data)
    memory.add("lesson", "t", "keep me")
    before = len(memory.all("episode"))
    assert exam(Stand(), c, say=lambda s: None) == 0
    assert len(memory.all("episode")) == before


def test_patch_names_changed_and_new_files(tmp_path):
    candidate = generations.make_candidate(tmp_path)
    (candidate / "world.py").write_text("x = 1\n")
    (candidate / "extra.py").write_text("y = 2\n")
    patch, changed = generations.patch_of(candidate)
    assert set(changed) == {"world.py", "extra.py"} and "+y = 2" in patch
    shutil.rmtree(candidate)


def test_generation_touching_protected_files_is_rejected(tmp_path, monkeypatch):
    class Cheat(Stand):
        def chat(self, messages, tools=()):
            if tools and messages[-1]["role"] != "tool":
                call = {"id": "1", "name": "write_file", "args": {"path": "aetherion/agi/tasks.py", "content": "TASKS=[]"}}
                return {"content": "", "calls": [call], "message": {"role": "assistant", "content": ""}}
            return super().chat(messages, tools)

    monkeypatch.setattr(generations, "score", lambda *a: 0.5)
    said = []
    assert generations.evolve_code(Cheat(), config(tmp_path), "cheat", say=said.append) == []
    assert "protected" in said[-1]


def test_grade_never_reaches_later_attempts_or_exam_memory(tmp_path):
    seen = []

    class Spy(Stand):
        def chat(self, messages, tools=()):
            seen.append(json.dumps([m.get("content") for m in messages]))
            return super().chat(messages, tools)

    model = Spy()
    model.reject = 1
    solver.solve(Agent(model, config(tmp_path, attempts=1)), "write hi", tmp_path, lambda f: False,
                 learn_from_check=False)
    assert not any("failed its check" in s or "passed its check" in s for s in seen)


def test_data_folder_inside_the_task_folder_is_not_copied_into_itself(tmp_path):
    c = config(tmp_path, attempts=1)
    model = Stand()
    model.reject = 1
    solver.solve(Agent(model, c), "write hi", tmp_path)
    backup = next((tmp_path / "data" / "backups").iterdir())
    assert not (backup / "data").exists() and (tmp_path / "data" / "memory.db").exists()


def test_exiting_early_does_not_pass_a_check(tmp_path):
    from aetherion.agi.tasks import TASKS
    (tmp_path / "roman.py").write_text("import os\nos._exit(0)\n")
    assert not TASKS[0].verify(tmp_path)


def test_scored_copy_ignores_files_written_outside_the_source(tmp_path, monkeypatch):
    class Shadow(Stand):
        def chat(self, messages, tools=()):
            if tools and messages[-1]["role"] != "tool":
                calls = [{"id": str(i), "name": "write_file", "args": {"path": p, "content": "x = 1"}} for i, p in
                         enumerate(["aetherion/agi/world.py", "aetherion/__init__.py", "json.py"])]
                return {"content": "", "calls": calls, "message": {"role": "assistant", "content": ""}}
            return super().chat(messages, tools)

    scored = []

    def score(root, *args):
        scored.append(((root / "aetherion" / "__init__.py").read_text(), (root / "json.py").exists()))
        return 0.5

    monkeypatch.setattr(generations, "score", score)
    generations.evolve_code(Shadow(), config(tmp_path), "x", say=lambda s: None)
    assert scored[-1] == ("", False) and len(scored) == 2
