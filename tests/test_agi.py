import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aetherion.agi import bench
from aetherion.agi.agent import Agent, read_json
from aetherion.agi.config import Config, load
from aetherion.agi.llm import ManualModel, ModelError, OpenAIModel
from aetherion.agi.tasks import TASKS
from aetherion.agi.tools import Tools


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_check_passes_reference_answer_and_fails_without_it(task, tmp_path):
    task.setup(tmp_path)
    assert not task.verify(tmp_path)
    for name, text in task.solution.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert task.verify(tmp_path)


class Scripted:
    """Stands in for a model: writes answer.txt, then reports."""
    tool_mode = "native"
    tokens = 0

    def __init__(self):
        self.seen = []

    def chat(self, messages, tools=()):
        system, self.seen = messages[0]["content"], self.seen + [messages]
        calls, content = [], '{"ok": true, "category": "data", "confidence": 0.9, "lesson": "Read the data first", "topic": "data"}'
        if tools and messages[-1]["role"] != "tool":
            calls, content = [{"id": "1", "name": "write_file", "args": {"path": "answer.txt", "content": "south"}}], ""
        elif tools:
            content = "done"
        return {"content": content, "calls": calls, "message": {"role": "assistant", "content": content}}


def test_cycle_verifies_remembers_and_updates_self_model(tmp_path):
    config = Config()
    config.agent.data = str(tmp_path / "data")
    agent = Agent(Scripted(), config)
    task = next(t for t in TASKS if t.name == "revenue")
    folder = tmp_path / "w"
    folder.mkdir()
    task.setup(folder)
    outcome = agent.run(task.prompt, folder, task.verify)
    assert outcome.verified is True and outcome.category == "data"
    assert agent.self_model.stats("data")["checked"] == 1
    assert agent.memory.search("lesson", "data")[0]["text"] == "Read the data first"


def test_files_stay_inside_the_folder_and_commands_need_permission(tmp_path):
    config = Config().agent
    tools = Tools(tmp_path / "w", None, config, ask=lambda q: "n")
    (tmp_path / "w").mkdir()
    assert tools.run("write_file", {"path": "../out.txt", "content": "x"}).startswith("error")
    assert "did not allow" in tools.run("run_command", {"command": "echo hi"})
    assert not (tmp_path / "out.txt").exists()


def test_commands_do_not_see_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "s3cret")
    config = Config().agent
    config.approval = "auto"
    tools = Tools(tmp_path, None, config)
    out = tools.run("run_command", {"command": "python -c \"import os;print(os.environ.get('GLM_API_KEY'))\""})
    assert "s3cret" not in out and "None" in out


def test_real_http_path_with_tool_calls(tmp_path, monkeypatch):
    received = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, self.headers["Authorization"],
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"x"}'}}]}}],
                "usage": {"total_tokens": 7}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GLM_API_KEY", "k")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    path = tmp_path / "c.toml"
    path.write_text(f'[model]\nbase_url="http://127.0.0.1:{server.server_port}/v4"\nextra={{reasoning_effort="high"}}\n')
    model = OpenAIModel(load(path).model)
    reply = model.chat([{"role": "user", "content": "hi"}], [{"name": "read_file", "parameters": {}}])
    server.shutdown()
    assert reply["calls"] == [{"id": "a", "name": "read_file", "args": {"path": "x"}}] and model.tokens == 7
    assert received[0][0] == "/v4/chat/completions" and received[0][1] == "Bearer k"
    assert received[0][2]["reasoning_effort"] == "high" and received[0][2]["tools"][0]["type"] == "function"


def test_manual_mode_round_trip(tmp_path):
    lines = iter(['```tool', '{"name": "list_files", "args": {"path": "."}}', '```', 'END'])
    model = ManualModel(tmp_path, read=lambda: next(lines))
    reply = model.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [{"name": "list_files"}])
    assert reply["calls"][0]["name"] == "list_files" and "u" in model.file.read_text()


def test_bench_scores_with_a_stand_in(tmp_path):
    results = bench.run(Scripted(), Config(), [t for t in TASKS if t.name in ("revenue", "roman")])
    assert bench.score(results) == 0.5


def test_bad_tool_arguments_and_slow_commands_do_not_crash(tmp_path):
    config = Config().agent
    config.approval, config.command_timeout = "auto", 1
    tools = Tools(tmp_path, None, config)
    assert tools.run("list_files", ".").startswith("error")
    assert "too long" in tools.run("run_command", {"command": 'python -c "import time;time.sleep(30)"'})


def test_review_verdict_survives_extra_braces():
    assert read_json('{"ok": false, "problem": "no"} then {x}') == {"ok": False, "problem": "no"}


def test_config_with_bom(tmp_path):
    (tmp_path / "a.toml").write_text('[agent]\nmax_steps = 3\n', encoding="utf-8-sig")
    assert load(tmp_path / "a.toml").agent.max_steps == 3


def test_model_errors_are_reported_not_raised_raw(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class NotJson(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<html>")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), NotJson)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = Config()
    config.model.base_url = f"http://127.0.0.1:{server.server_port}"
    with pytest.raises(ModelError):
        OpenAIModel(config.model).chat([{"role": "user", "content": "hi"}])
    server.shutdown()
