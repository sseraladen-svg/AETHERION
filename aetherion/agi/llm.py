"""The connection to the model. Everything else talks to Model.chat only, so any model can be plugged in."""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .tools import HIDDEN


class ModelError(RuntimeError):
    pass


TEXT_PROTOCOL = """You can use tools. To use one, reply with a fenced block exactly like this and nothing after it:
```tool
{"name": "tool_name", "args": {...}}
```
Use one block per reply. When the task is finished, reply in plain text without a block. Tools:
"""


def parse_text_call(content):
    match = re.search(r"```tool\s*\n(.*?)\n```", content, re.S)
    if not match:
        return []
    try:
        call = json.loads(match.group(1))
        return [{"id": "text", "name": call["name"], "args": call.get("args", {})}]
    except (ValueError, KeyError, TypeError):
        return [{"id": "text", "name": "invalid", "args": {}}]


class OpenAIModel:
    """z.ai, vLLM, SGLang, llama.cpp, LM Studio and Ollama all accept this format."""

    def __init__(self, settings):
        self.settings = settings
        HIDDEN.add(settings.api_key_env.upper())
        self.tool_mode = settings.tool_mode
        self.tokens = 0

    def _post(self, body):
        s = self.settings
        headers = {"Content-Type": "application/json"}
        if s.api_key:
            headers["Authorization"] = f"Bearer {s.api_key}"
        request = urllib.request.Request(s.base_url.rstrip("/") + "/chat/completions",
                                         json.dumps(body).encode(), headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=s.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                if error.code not in (429, 500, 502, 503) or attempt == 3:
                    raise ModelError(f"the model server answered {error.code}: {detail}") from None
            except (OSError, http.client.HTTPException, ValueError) as error:  # dropped, cut off or not JSON
                if attempt == 3:
                    raise ModelError(f"cannot reach {s.base_url}: {error}") from None
            time.sleep(2 ** attempt)

    def chat(self, messages, tools=()):
        body = {"model": self.settings.name, "messages": messages, **self.settings.extra}
        if tools and self.tool_mode == "native":
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        data = self._post(body)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ModelError(f"unexpected reply: {str(data)[:300]}") from None
        self.tokens += (data.get("usage") or {}).get("total_tokens", 0)
        content = message.get("content") or ""
        if self.tool_mode == "text":
            calls = parse_text_call(content) if tools else []
        else:
            calls = []
            for number, c in enumerate(message.get("tool_calls") or []):
                function = c.get("function") or {}
                args = function.get("arguments") or "{}"
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = None
                c.setdefault("id", f"call_{self.tokens}_{number}")  # the tool result must refer to it
                calls.append({"id": c["id"], "name": str(function.get("name")), "args": args})
        return {"content": content, "calls": calls, "message": message}


class ManualModel:
    """For a model you only have in a web page: you carry each prompt and reply across by hand."""

    tool_mode = "text"
    tokens = 0

    def __init__(self, folder=".", read=input):
        self.file = Path(folder) / "prompt_for_model.txt"
        self.read = read
        self.sent = 0

    def chat(self, messages, tools=()):
        if len(messages) < self.sent or len(messages) <= 2:
            self.sent = 0  # a new conversation
        new = [m for m in messages[self.sent:] if m["role"] != "assistant"]
        self.file.write_text("\n\n".join(m["content"] for m in new), encoding="utf-8")
        fresh = "Start a NEW chat, then paste" if self.sent == 0 else "In the SAME chat, paste"
        print(f"\n--- {fresh} the text in {self.file} ---\nThen paste the reply here and end with a line: END")
        lines = []
        while (line := self.read()) != "END":
            lines.append(line)
        content = "\n".join(lines)
        self.sent = len(messages) + 1
        return {"content": content, "calls": parse_text_call(content) if tools else [],
                "message": {"role": "assistant", "content": content}}


def connect(settings, folder="."):
    if settings.backend == "manual":
        return ManualModel(folder)
    if settings.backend == "openai":
        return OpenAIModel(settings)
    raise ValueError(f"unknown backend {settings.backend!r}")
