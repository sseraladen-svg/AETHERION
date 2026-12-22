# AETHERION

A small platform for testing AI ideas against baselines. It is not AGI.

## Run (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
python -m aetherion.run
```

## Parts
- `aetherion/core.py`: memory, safe calculator, planner, agent, message board
- `aetherion/experiments.py`: six experiments, each with a baseline
- `aetherion/run.py`: runs 20 seeds and writes `docs/experiment_log.md`

## Limits
- All experiments are toy problems. An "accepted" result holds only for that setup.
- Quantum results come from a simulator.
- The message board is in memory only; there are no autonomous research agents.
- No language model, robotics, neuromorphic hardware or dashboard yet.
