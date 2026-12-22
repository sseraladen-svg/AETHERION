# CONTEXT
Updated: 2026-12-22

## Goal
A platform that tests increasingly general AI abilities with measured experiments. AGI is not guaranteed.

## Stack
Python 3.11+, NumPy, SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: first experiments
- aetherion/more.py, improve.py, system.py, dashboard.py, labs.py, rest.py, researcher.py
- aetherion/mind.py: act, remember, plan, explore loop
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- 37 experiments, research loop, dashboard, joined run, coverage checklist
- rest.py is not yet independently reviewed

## Results (docs/experiment_log.md)
- 8 beat their baseline, 29 did not. All toy problems.

## Decisions
- Every claim needs the strongest simple baseline found, then held-out seeds
- NumPy only: small problems do not need more

## Open bugs
- None known

- Rule-breaking study (docs/safety_study.md): an agent told when it is watched broke the rule more when unwatched

- Self-modification (aetherion/evolve.py): rewrites one maze rule; no gain on the current rule, improved a weak one

## Next
1. Independent review of aetherion/rest.py
2. Make the adopted maze setting the default
