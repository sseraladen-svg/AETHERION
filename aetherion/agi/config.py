"""Settings, read from a TOML file. The API key is read from an environment variable, never from the file."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Model:
    backend: str = "openai"          # "openai" (any compatible server) or "manual" (copy and paste)
    base_url: str = "http://localhost:8000/v1"
    name: str = "glm-5.3"
    api_key_env: str = "GLM_API_KEY"
    tool_mode: str = "native"        # "native" function calling, or "text" for models without it
    timeout: int = 600
    extra: dict = field(default_factory=dict)  # sent with every request, e.g. reasoning_effort

    @property
    def api_key(self):
        return os.environ.get(self.api_key_env, "")


@dataclass
class Agent:
    max_steps: int = 30
    attempts: int = 2                # tries per task, with the reviewer's objection fed back
    approval: str = "ask"            # commands: "ask" you each time, "auto", or "deny"
    command_timeout: int = 60
    context_chars: int = 6000        # size of the shared workspace shown to the model
    review: bool = True
    use_memory: bool = True
    use_skills: bool = True
    use_self_model: bool = True
    data: str = "agent_data"
    strategies: int = 3              # different approaches to try before giving up
    predict: bool = True             # state what each command should do, and score it


@dataclass
class Config:
    model: Model = field(default_factory=Model)
    agent: Agent = field(default_factory=Agent)


def load(path: str | Path = "aetherion.toml") -> Config:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    config = Config()
    for section, target in (("model", config.model), ("agent", config.agent)):
        known = {f.name for f in fields(target)}
        for key, value in raw.get(section, {}).items():
            if key not in known:
                raise ValueError(f"unknown setting [{section}] {key}")
            setattr(target, key, value)
    return config
