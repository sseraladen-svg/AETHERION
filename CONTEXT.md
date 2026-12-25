# CONTEXT
Updated: 2026-12-25

## Goal
Build AGI. Not reached. Project closed by the user.

## Stack
Python 3.11+ standard library (agent); NumPy, PyTorch (experiments); SQLite; Docker; pytest

## Key files
- README.md: overview, how to run, limits
- aetherion/agi/: agent around any OpenAI-compatible model, with web dashboard
- docs/ARCHITECTURE.md: design, commands, safety
- docs/FINDINGS.md: experiments and results
- aetherion/ace/: puzzle mind (30 experiments)
- interface/: browser console

## State
- Agent: skills, goals, practice, command prediction, review, retries, gated self-patching, dashboard
- Tested with stand-in models only; container builds in CI
- Never run on a real model

## Not finished
- Real-model evaluation; harder exam tasks
- Self-model does not beat a plain average; second workspace pass hurts; self-change overfits
- No second task domain

## Decisions
- No model training: the user connects their own model (GLM or other)
- Code changes by the agent need `promote`: a higher score can be gamed

## Next
- Nothing planned. To resume: connect a model, run doctor, then exam
