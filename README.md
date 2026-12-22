# AETHERION

A small platform for testing AI ideas against baselines. It is not AGI.

## Run (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
python -m aetherion.run
python -m aetherion.improve
python -m aetherion.dashboard
```

## Parts
- `aetherion/core.py`: memory, safe calculator, planner, agent, message board
- `aetherion/experiments.py`: experiments with baselines (more in `more.py`)
- `aetherion/mind.py`: one loop that acts, remembers, plans and explores in a maze
- `aetherion/improve.py`, `dashboard.py`: parameter tuning and local dashboard
- `aetherion/run.py`: runs 20 plus 20 fresh seeds and writes `docs/experiment_log.md`

## Limits
- All experiments are toy problems. An "accepted" result holds only for that setup.
- Quantum results come from a simulator.
- The message board saves to SQLite; there are no autonomous research agents.
- No language model, robotics or neuromorphic hardware.
