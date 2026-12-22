"""Local dashboard. Every page load reads the current files. Run: python -m aetherion.dashboard"""
from __future__ import annotations

import html
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def _load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _table(headers, rows) -> str:
    def cells(row, tag):
        return "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row)

    body = "".join(f"<tr>{cells(r, 'td')}</tr>" for r in rows)
    return f"<table><tr>{cells(headers, 'th')}</tr>{body}</table>"


def page(docs: str | Path = Path(__file__).parent.parent / "docs") -> str:
    folder = Path(docs)
    results = _load(folder / "results.json", [])
    improvements = _load(folder / "improvements.json", {"history": []})
    claims = []
    if (folder / "board.db").exists():
        db = sqlite3.connect(folder / "board.db")
        try:
            claims = [json.loads(r[0]) for r in db.execute("SELECT data FROM claims ORDER BY id")]
        except sqlite3.Error:
            claims = []
        db.close()
    counts: dict = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    try:
        milestones = (folder / "roadmap.md").read_text(encoding="utf-8")
    except OSError:
        milestones = "no roadmap file"
    parts = [
        "<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='10'>",
        "<title>AETHERION</title><style>body{font:14px sans-serif;margin:16px}"
        "table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 8px}</style>",
        "<h1>AETHERION</h1>",
        f"<p>Experiments: {len(results)} {html.escape(str(counts))}. CPU cores: {os.cpu_count()}.</p>",
        "<h2>Experiments</h2>",
        _table(["name", "method", "baseline", "verdict", "seconds"],
               [[r["name"], *(round(r[k], 3) if k in r else "-" for k in ("method", "baseline")),
                 r["verdict"], r.get("seconds", "-")] for r in results]),
        "<h2>Errors</h2>",
        _table(["name", "error"], [[r["name"], r["error"]] for r in results if "error" in r]),
        "<h2>Message board</h2>",
        _table(["author", "claim", "reviews"],
               [[c["author"], c["claim"],
                 "; ".join(f"{v['reviewer']}: {v['reason']}" for v in c["reviews"])] for c in claims]),
        "<h2>Self-improvement (recommended settings, not applied automatically)</h2>",
        _table(["tried", "dev gain", "adopted"],
               [[h["tried"], round(h["dev_gain"], 2), h["adopted"]] for h in improvements["history"]]),
        "<h2>Milestones</h2>", f"<pre>{html.escape(milestones)}</pre>",
    ]
    return "".join(parts)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print("http://127.0.0.1:8000")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
