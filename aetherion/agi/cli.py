"""Command line. Run: python -m aetherion.agi --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import bench
from .agent import Agent
from .config import load
from .evolve import evolve, improve_code
from .llm import ModelError, connect


def main(argv=None):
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
    improve = sub.add_parser("improve", help="let it propose a change to its own code")
    improve.add_argument("goal")
    for command in (scored, evo):
        command.add_argument("--run-code", action="store_true",
                             help="agree that model-written code runs on this machine without asking")
    args = parser.parse_args(argv)

    if args.command in ("bench", "evolve") and not args.run_code:
        sys.exit("This runs model-written code and commands without asking, and nothing sandboxes them.\n"
                 "Use a virtual machine or container, then add --run-code.")
    config = load(args.config)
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
            outcome = Agent(model, config, prompts, say=print).run(args.task, args.folder)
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
        else:
            improve_code(model, config, args.goal)
    except ModelError as error:
        sys.exit(f"Model problem: {error}")
    except KeyboardInterrupt:
        sys.exit("Stopped.")
