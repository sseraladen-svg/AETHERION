# CONTEXT
Updated: 2026-12-22

## Goal
A platform that tests increasingly general AI abilities with measured experiments. AGI is not guaranteed.

## Stack
Python 3.11+, NumPy, SQLite, pytest

## Key files
- aetherion/core.py: memory, tools, planner, agent, message board
- aetherion/experiments.py: nine experiments
- aetherion/mind.py: act, remember, plan, explore loop
- aetherion/run.py: evaluation and report
- docs/experiment_log.md: latest results

## Done
- Core, maze loop, message board saved to SQLite, nine experiments, 27 tests pass
- First six experiments reviewed independently; the newer three are not yet

## Results
- Beat baseline: replay (2 and 5 tasks), world-model planning, evolution search, curious maze exploration, intervention with a hidden cause (textbook case)
- Did not: quantum kernel (no clear gain), spiking (worse), intervention with a known cause (tie)

## Decisions
- Every claim is compared with a strong simple baseline: weak ones gave false wins
- NumPy only for now: small problems do not need more

## Open bugs
- None known

## Next
1. Independent review of the three newer experiments
2. Maze with moving walls, to test whether memory updates
3. Automated research loop (needs a language model and API key)
