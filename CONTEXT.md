# CONTEXT
Updated: 2026-12-22

## Goal
A platform that tests increasingly general AI abilities with measured experiments. AGI is not guaranteed.

## Stack
Python 3.11+, NumPy, SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: first experiments
- aetherion/more.py, improve.py, system.py, dashboard.py
- aetherion/mind.py: act, remember, plan, explore loop
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- 18 experiments, 41 tests, dashboard, parameter tuning, joined system run, docs records
- Two independent reviews; the changes after the second one are not yet reviewed

## Results (docs/experiment_log.md)
- 8 beat their baseline, 10 did not. All are toy problems.

## Decisions
- Every claim needs the strongest simple baseline found, then a repeat on fresh seeds
- NumPy only: small problems do not need more

## Open bugs
- None known

## Next
1. Independent review of the newest baselines and code
2. Theorem proving and robotics experiments
3. Research agents (need an API key set as an environment variable)
