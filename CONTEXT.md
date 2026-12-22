# CONTEXT
Updated: 2026-12-22

## Goal
A platform that tests increasingly general AI abilities with measured experiments. AGI is not guaranteed.

## Stack
Python 3.11+, NumPy, SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: first experiments
- aetherion/more.py, improve.py, system.py, dashboard.py, labs.py, researcher.py
- aetherion/mind.py: act, remember, plan, explore loop
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- 24 experiments, 50 tests, research loop, dashboard, joined run, coverage checklist
- Three independent reviews; the fixes after the third are not yet reviewed

## Results (docs/experiment_log.md)
- 5 beat their baseline (2 of them are textbook checks), 19 did not. All toy problems.

## Decisions
- Every claim needs the strongest simple baseline found, then held-out seeds
- NumPy only: small problems do not need more

## Open bugs
- None known

## Next
1. Items marked "Not done" in docs/coverage.md
2. Make the adopted maze setting the default
