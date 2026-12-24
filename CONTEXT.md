# CONTEXT
Updated: 2026-12-22

## Goal
Build AGI with one learned brain. Current state is an early step, not AGI.

## Stack
Python 3.11+, NumPy, PyTorch (brain only), SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: first experiments
- aetherion/more.py, improve.py, system.py, dashboard.py, labs.py, rest.py, researcher.py
- aetherion/mind.py: act, remember, plan, explore loop
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- Web console in interface/ (runs the brains, shows data flow)
- Partial-view brain with memory: memory helps only under tight step limits
- Code writer (aetherion/coder.py): reuse needs fewer attempts, does not solve more tasks
- Learned brain (aetherion/brain.py): 99-100% on unused 6x6 worlds, one kind never trained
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
1. Larger partial-view worlds where memory is required; repeat with several training seeds
2. Fix the world model (6% right for moves not taken), then plan with it
3. Measure faster learning of new world kinds
