"""What the agent can do. File tools are confined to the task folder; commands need permission."""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path


def spec(name, description, /, **params):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params)}}


SPECS = [
    spec("list_files", "List files under a folder", path="folder, '.' for the task folder"),
    spec("read_file", "Read a text file", path="file path"),
    spec("write_file", "Create or replace a text file", path="file path", content="full file content"),
    spec("run_command", "Run a shell command in the task folder and get its output", command="the command",
         expect="what you predict: success or failure"),
    spec("save_skill", "Keep a reusable piece of code for future tasks", name="short_name",
         description="what it does and when to use it", code="module source",
         test="python code that imports the module by name and asserts it works"),
    spec("recall", "Search long-term memory", query="what to look for"),
]


HIDDEN = set()  # further variable names to keep from commands, e.g. a custom API key name


def clean_env():
    """The environment without anything that looks like a password or key."""
    secret = ("KEY", "TOKEN", "SECRET", "PASSWORD")
    return {k: v for k, v in os.environ.items() if k.upper() not in HIDDEN and not any(s in k.upper() for s in secret)}


def shell(command, folder, timeout):
    """Run a command; on timeout stop it together with everything it started."""
    windows = os.name == "nt"
    process = subprocess.Popen(command, shell=True, cwd=folder, env=clean_env(), text=True, errors="replace",
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=not windows)
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if windows:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return None
    return f"exit code {process.returncode}\n{output}"


class Tools:
    def __init__(self, folder, memory, settings, ask=input, world=None):
        self.world = world
        self.folder = Path(folder).resolve()
        self.memory = memory
        self.settings = settings
        self.ask = ask
        self.log = []

    def specs(self):
        return [s for s in SPECS if s["name"] != "save_skill" or self.settings.use_skills]

    def _path(self, name):
        path = (self.folder / name).resolve()
        if path != self.folder and self.folder not in path.parents:
            raise PermissionError("path is outside the task folder")
        return path

    def run(self, name, args):
        try:
            if not isinstance(args, dict):
                return "error: the arguments must be a JSON object"
            if name not in {s["name"] for s in self.specs()}:
                return f"error: no tool called {name}"
            result = getattr(self, name)(**args)
        except Exception as error:  # the model sees the error and can correct itself
            result = f"error: {type(error).__name__}: {error}"
        self.log.append({"tool": name, "args": {k: str(v)[:200] for k, v in (args.items() if isinstance(args, dict) else ())},
                         "result": result[:200]})
        return result if len(result) <= 8000 else result[:4000] + "\n...cut...\n" + result[-4000:]

    def list_files(self, path="."):
        inside = [p.relative_to(self.folder) for p in sorted(self._path(path).rglob("*")) if p.is_file()]
        files = [str(p) for p in inside if not any(q.startswith(".") or q == "__pycache__" for q in p.parts)]
        return "\n".join(files[:300]) or "(empty)"

    def read_file(self, path):
        return self._path(path).read_text(encoding="utf-8", errors="replace")

    def write_file(self, path, content):
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    def run_command(self, command, expect=""):
        policy = self.settings.approval
        if policy == "ask":
            if self.ask(f"\nThe agent wants to run:\n  {command}\nAllow? [y/N] ").strip().lower() != "y":
                return "error: the user did not allow this command"
        elif policy != "auto":
            return "error: running commands is turned off"
        output = shell(command, self.folder, self.settings.command_timeout)
        result = "error: the command took too long and was stopped" if output is None else output
        if self.world and self.settings.predict:
            forecast = self.world.forecast(command)
            if self.world.observe(command, str(expect), result.startswith("exit code 0")) is False:
                result += "\nSURPRISE: you predicted the opposite. Work out why before going on."
            if forecast:
                result += f"\nHistory: {forecast}."
        return result

    def save_skill(self, name, description, code, test):
        from .skills import Skills

        consent = False
        if self.settings.approval == "ask":
            question = f"\nTo save a skill, its test must run:\n{code}\n--- test ---\n{test}\nAllow? [y/N] "
            consent = self.ask(question).strip().lower() == "y"
        if Skills(self.memory, self.settings).add(name, description, code, test, consent):
            return f"saved skill {name}"
        return "error: not saved. The name must be snake_case and the test must be allowed to run and pass."

    def recall(self, query):
        found = [f"{kind}: {i['key']}: {i['text']}" + (f"\n{i['data']['code']}" if "code" in i["data"] else "")
                 for kind in ("lesson", "skill", "episode") for i in self.memory.search(kind, query)]
        return "\n".join(found) or "nothing found"
