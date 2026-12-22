# CONTEXT
Updated: 2026-12-22

## Goal
A platform that tests increasingly general AI abilities with measured experiments. AGI is not guaranteed.

## Stack
Python 3.11+, NumPy, SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: six experiments
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- Core parts and six experiments, 21 tests pass
- Independent review; weak baselines replaced

## Results
- Beat baseline: replay, world-model planning, evolution search
- Did not: quantum kernel (no clear gain), spiking (worse), causal intervention (tie)

## Decisions
- Every claim is compared with a strong simple baseline: weak ones gave false wins
- NumPy only for now: small problems do not need more

## Open bugs
- None known

## Next
1. Harder test problems (larger grids, more tasks, hidden causes)
2. Connect agent, memory, planner and world model into one loop
3. Save the message board to SQLite
4. Automated research loop (needs a language model and API key)
