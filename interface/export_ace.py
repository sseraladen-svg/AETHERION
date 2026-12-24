"""Train the unified mind on practice tasks and write what the console needs. Run from the repo root."""
import json
from pathlib import Path

from aetherion.ace.brain import Guide
from aetherion.ace.dsl import stream
from aetherion.ace.mind import Config, Mind

guide = Guide().train()
mind = Mind(Config(), guide)
for world in range(6):
    mind.practise(stream(5000 + world, 60, world=world), 60)
state = mind.state()
del state["config"]
report = json.loads(Path("docs/ace_results.json").read_text())
rows = [{"id": e["id"], "title": e["title"], "metric": e["metric"],
         **{k: {f: e[k][f] for f in ("variant", "baseline", "verdict")} for k in ("familiar", "unfamiliar")}}
        for e in report["experiments"]]
# A sample of tasks the mind never practised on, and what the Python version does with them (parity check).
held = stream(9999, 100)
check = json.loads(json.dumps(state))
python_right = 0
for task in held:
    twin = Mind(Config(), guide)
    twin.restore({**json.loads(json.dumps(check)), "config": None})
    python_right += twin.solve(task, learn=False)["correct"]
Path("interface/ace_data.json").write_text(json.dumps(
    {"guide": [w.tolist() for w in guide.w], "state": state, "experiments": rows,
     "seeds": report["seeds"], "held": held, "python_right": python_right}, separators=(",", ":")))
print("skills", len(state["skills"]), "memory", len(state["memory"]), "python solves", python_right, "/ 100")
