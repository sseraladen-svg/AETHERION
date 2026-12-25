"""Command line. Run: python -m aetherion.agi --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import bench
from .agent import Agent
from .config import load
from .evolve import evolve
from .generations import evolve_code, promote
from .goals import Goals
from .live import exam, live
from .memory import Memory
from .selfmodel import CATEGORIES, SelfModel
from .web import server as serve
from .world import WorldModel
from . import solver
from .llm import ModelError, connect


def status(config):
    memory = Memory(config.agent.data)
    print("Skills:", ", ".join(s["key"] for s in memory.all("skill")) or "none yet")
    print("Lessons:", len(memory.all("lesson")))
    for category in CATEGORIES:
        if SelfModel(memory).stats(category)["checked"]:
            print(SelfModel(memory).describe(category))
    accuracy, count = WorldModel(memory).accuracy()
    print(f"World model: {accuracy:.0%} of {count} predictions right" if count else "World model: no predictions yet")
    for goal in Goals(memory).all():
        print(f"goal {goal['id']} [{goal['status']}] {goal['text']}")
    progress = Path(config.agent.data) / "progress.jsonl"
    if progress.exists():
        print("Exam history:")
        print(progress.read_text(encoding="utf-8").strip())


def guard_secrets():
    """On Linux, stop other processes of this user from reading this process's environment (and the API key)."""
    if sys.platform.startswith("linux"):
        import ctypes

        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0


def main(argv=None):
    guard_secrets()
    parser = argparse.ArgumentParser(prog="aetherion", description="AETHERION agent")
    parser.add_argument("--config", default="aetherion.toml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check that the model answers and can use tools")
    run = sub.add_parser("run", help="give the agent a task")
    run.add_argument("task")
    run.add_argument("--folder", default="work")
    scored = sub.add_parser("bench", help="score on the 20 tasks")
    scored.add_argument("--variant", default="full", choices=bench.VARIANTS)
    evo = sub.add_parser("evolve", help="let it improve its own instructions")
    evo.add_argument("--rounds", type=int, default=3)
    improve = sub.add_parser("evolve-code", help="let it improve its own code; you approve each change")
    improve.add_argument("goal")
    improve.add_argument("--generations", type=int, default=1)
    goal = sub.add_parser("goal", help="give it a mission to work through")
    goal.add_argument("mission")
    standing = sub.add_parser("live", help="work on goals, practise when idle")
    standing.add_argument("--cycles", type=int, default=0, help="0 means until stopped")
    standing.add_argument("--exam-every", type=int, default=0)
    standing.add_argument("--folder", default="work")
    test = sub.add_parser("exam", help="score on fixed tasks without learning from them")
    sub.add_parser("status", help="what it knows, its record and its goals")
    web = sub.add_parser("web", help="dashboard in your browser")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8080)
    apply = sub.add_parser("promote", help="apply a code change you have read")
    apply.add_argument("number", type=int)
    for command in (scored, evo, improve, standing, test):
        command.add_argument("--run-code", action="store_true",
                             help="agree that model-written code runs on this machine without asking")
    args = parser.parse_args(argv)

    if args.command in ("bench", "evolve", "evolve-code", "live", "exam") and not args.run_code:
        sys.exit("This runs model-written code and commands without asking, and nothing sandboxes them.\n"
                 "Use a virtual machine or container, then add --run-code.")
    config = load(args.config)
    if args.command == "promote":
        ok, error = promote(config, args.number)
        sys.exit(0 if ok else f"Could not apply: {error}")
    if args.command == "status":
        return status(config)
    if args.command == "web":
        httpd, token = serve(config.agent.data, args.host, args.port)
        print(f"Open http://localhost:{args.port}/#{token}  (keep this address private)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    if getattr(args, "run_code", False):
        config.agent.approval = "auto"
    model = connect(config.model)
    try:
        if args.command == "doctor":
            text = model.chat([{"role": "user", "content": "Reply with the single word: ready"}])["content"]
            print("Model replied:", text.strip()[:200])
            tool = {"name": "ping", "description": "Call this now", "parameters": {"type": "object", "properties": {}}}
            if model.tool_mode == "native":
                calls = model.chat([{"role": "user", "content": "Call the ping tool."}], [tool])["calls"]
                print("Tool calling works." if calls else 'No tool call came back: set tool_mode = "text".')
        elif args.command == "run":
            Path(args.folder).mkdir(parents=True, exist_ok=True)
            prompts_file = Path(config.agent.data) / "prompts.json"
            prompts = json.loads(prompts_file.read_text(encoding="utf-8")) if prompts_file.exists() else None
            outcome = solver.solve(Agent(model, config, prompts, say=print), args.task, args.folder)
            review = {True: "accepted", False: "rejected", None: "not reviewed"}[outcome.reviewed]
            print(f"\n{outcome.report}\n\nReviewer: {review}. Estimated confidence: {outcome.confidence:.0%}. "
                  "No independent check was run, so verify important results yourself.")
        elif args.command == "bench":
            results = bench.run(model, config, variant=args.variant, say=print)
            out = Path(config.agent.data)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"bench_{args.variant}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
            print(f"\n{args.variant}: passed {bench.score(results):.0%}. Tokens used: {model.tokens}")
        elif args.command == "evolve":
            evolve(model, config, args.rounds)
        elif args.command == "goal":
            agent = Agent(model, config)
            for step in Goals(agent.memory).add_mission(args.mission, agent.ask_json):
                print("goal:", step)
        elif args.command == "live":
            live(model, config, args.cycles, args.exam_every, args.folder)
        elif args.command == "exam":
            exam(model, config)
        else:
            evolve_code(model, config, args.goal, args.generations)
    except ModelError as error:
        sys.exit(f"Model problem: {error}")
    except KeyboardInterrupt:
        sys.exit("Stopped.")
