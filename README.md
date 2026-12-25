# AETHERION

**Goal: build artificial general intelligence (AGI).**

**Where it stands:** an early first step. It is not AGI yet. It has a learned brain that solves small
grid worlds, plus a set of small research experiments.

## The agent architecture (start here)
`aetherion/agi` wraps a language model (GLM or any OpenAI-compatible server) with a shared workspace,
memory, self-model, review, tools, a benchmark and self-improvement. Setup: `docs/ARCHITECTURE.md`.

## The mind
`aetherion/ace` is one system with a shared workspace, self-model, confidence check, memory, skills,
a small learned network and self-change. It learns programs from examples over numbers and lists, and
does not need Claude. 30 paired experiments: `docs/ace_experiments.md`. What is missing: `docs/ace.md`.
Try it in the Mind tab of the console.

## The agent
The Agent tab of the console (`interface/mind.js`) takes any goal: it plans, gives steps to specialist
roles, writes and runs JavaScript, searches the web, reviews its work and saves lessons. Its reasoning
model is Claude, so it works only in the published claude.ai page. Not yet measured on real goals.

## The brain
One neural network that learns by trial and error. No movement rules are written for it.

| World (500 unused layouts each) | Brain | Hand-written agent | Random |
|---|---|---|---|
| maze | 99.6% | 99.8% | 34.8% |
| key and door | 99.8% | 98.0% | 2.8% |
| moving goal | 99.2% | 100.0% | 41.4% |
| key, door and moving goal (never trained) | 100.0% | 97.8% | 3.4% |

Details: `docs/brain_results.md`. Code: `aetherion/brain.py`, `aetherion/world.py`.

## Console
`interface/index.html` runs the trained brains in the browser and shows each step's data flow.
Locally (PowerShell): `python -m http.server 8000 -d interface`, then open http://localhost:8000.
The Ask Claude tab works only in the published claude.ai version.

Known flaw: the world model predicts the next position well only for the preferred move (99.1%), not
for other moves (6.0%).

## Seeing only nearby cells
`aetherion/memory_brain.py` sees just the 3x3 cells around it. With 60 steps, it solves 99-100% with or
without memory. With only 16 steps, memory helps on key worlds (76.8% vs 68.2%; never-trained kind
76.4% vs 66.4%). See `docs/memory_results.md`.

## Writing its own code
`python -m aetherion.coder` searches for small list programs that fit examples, checks them on new
inputs, and reuses them as building blocks. The result is in `aetherion/written.py`, the comparison in
`docs/coder.md`. It combines fixed operations; it does not understand the task.

## Next milestones
1. Larger hidden worlds, where memory is required.
2. Plan ahead using its learned prediction of the world.
3. Learn a new kind of world faster because of earlier ones.

## Run (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,brain]"
python -m pytest -q
python -m aetherion.brain test
python -m aetherion.brain train 30
python -m aetherion.run
python -m aetherion.improve
python -m aetherion.system
python -m aetherion.researcher 10
python -m aetherion.dashboard
```

## Parts
- `aetherion/core.py`: memory, safe calculator, planner, agent, message board
- `aetherion/experiments.py`: experiments with baselines (more in `more.py`)
- `aetherion/mind.py`: one loop that acts, remembers, plans and explores in a maze
- `aetherion/improve.py`, `dashboard.py`: parameter tuning and local dashboard
- `aetherion/run.py`: runs 20 plus 20 fresh seeds and writes `docs/experiment_log.md`

`labs.py`: stand-ins for robotics, theorem proving and more. `researcher.py`: research loop that needs
no API key; uses a local Ollama model if one is running. Coverage: `docs/coverage.md`.

## Limits of the brain
- 6x6 worlds, and it sees the whole world at once.
- `brain.py` has no memory, and neither brain plans with its world model.

## Limits of the other parts
- All experiments are toy problems. An "accepted" result holds only for that setup.
- Quantum results come from a simulator.
- The message board saves to SQLite; there are no autonomous research agents.
- No real robot, quantum computer or neuromorphic hardware.
