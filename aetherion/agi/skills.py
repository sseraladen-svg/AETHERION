"""Skills: working code distilled from solved tasks, kept only if its own test passes."""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from .tools import shell

DISTILL = ("A task was just solved and verified. If some part is worth reusing on DIFFERENT tasks, give it as a "
           'small general Python module with a test. Reply with JSON only: {"name": "snake_case, or empty", '
           '"description": "what it does", "code": "module source", "test": "python code that imports the module '
           'by name and asserts it works"}. Use an empty name if nothing is worth keeping.')


class Skills:
    def __init__(self, memory, settings):
        self.memory = memory
        self.settings = settings

    def add(self, name, description, code, test, consent=False):
        """Store only after the test passes in an empty folder."""
        if not (isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name)) or not code or not test:
            return False
        if self.settings.approval != "auto" and not consent:
            return False  # testing means running model-written code, which needs consent
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / f"{name}.py").write_text(str(code), encoding="utf-8")
            (Path(folder) / "test_skill.py").write_text(str(test), encoding="utf-8")
            result = shell("python test_skill.py", folder, self.settings.command_timeout)
        if not result or not result.startswith("exit code 0"):
            return False
        self.memory.add("skill", name, str(description)[:300], {"code": str(code)})
        return True

    def install(self, task, folder):
        """Copy the skills that match the task into its folder so it can import them."""
        found = self.memory.search("skill", task)
        if found:
            target = Path(folder) / "skills"
            target.mkdir(exist_ok=True)
            (target / "__init__.py").write_text("", encoding="utf-8")
            for item in found:
                (target / f"{item['key']}.py").write_text(item["data"]["code"], encoding="utf-8")
        return found

    @staticmethod
    def remove(folder):
        shutil.rmtree(Path(folder) / "skills", ignore_errors=True)
