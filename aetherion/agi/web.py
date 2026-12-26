"""Web dashboard: watch the agent and give it missions. It never runs code or calls the model."""
from __future__ import annotations

import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .goals import Goals
from .memory import Memory
from .selfmodel import CATEGORIES, SelfModel
from .world import WorldModel

PAGE = Path(__file__).with_name("web.html")


def token_for(data):
    path = Path(data) / "web_token"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        path.chmod(0o600)
    return path.read_text(encoding="utf-8").strip()


def lines(path, last=200):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-last:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a line still being written
    return out


def state(data):
    data = Path(data)
    memory = Memory(data)
    try:
        accuracy, predictions = WorldModel(memory).accuracy()
        self_model = SelfModel(memory)
        return {
            "goals": Goals(memory).all(),
            "skills": [{"name": s["key"], "description": s["text"], "code": s["data"].get("code", "")}
                       for s in memory.all("skill")],
            "lessons": [s["text"] for s in memory.all("lesson")][-50:],
            "tasks_done": len(memory.all("episode")),
            "practice": [p["data"]["passed"] for p in memory.all("practice")],
            "record": {c: self_model.stats(c) for c in CATEGORIES if self_model.stats(c)["checked"]},
            "world": {"accuracy": accuracy, "predictions": predictions},
            "exams": lines(data / "progress.jsonl"),
            "activity": lines(data / "activity.jsonl"),
            "patches": [{"name": p.name, "text": p.read_text(encoding="utf-8")[:20000]}
                        for p in sorted((data / "generations").glob("*.patch"))],
        }
    finally:
        memory.db.close()


def server(data, host="127.0.0.1", port=8080):
    token = token_for(data)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; "
                             "form-action 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            given = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return secrets.compare_digest(given, f"Bearer {token}".encode())

        def do_GET(self):
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html")
            if self.path != "/api/state":
                return self.reply(404, {"error": "not found"})
            if not self.allowed():
                return self.reply(401, {"error": "wrong or missing token"})
            try:
                return self.reply(200, state(data))
            except Exception as error:  # the database may be busy for a moment
                return self.reply(503, {"error": str(error)})

        def do_POST(self):
            if self.path != "/api/goal":
                return self.reply(404, {"error": "not found"})
            if not self.allowed():
                return self.reply(401, {"error": "wrong or missing token"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                text = json.loads(self.rfile.read(length))["mission"].strip() if 0 < length <= 10000 else ""
            except (ValueError, KeyError, TypeError, AttributeError):
                text = ""
            if not text:
                return self.reply(400, {"error": "write a mission of up to 10,000 characters"})
            memory = Memory(data)
            Goals(memory).add(text)
            memory.db.close()
            return self.reply(200, {"ok": True})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler), token
