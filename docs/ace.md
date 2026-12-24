# The unified mind (aetherion/ace): what is built, measured and missing

One system that learns programs from examples over whole numbers and lists. Run `python -m aetherion.ace`
(progress is kept in `ace_memory.db`), `python -m aetherion.ace.experiments` for the 30 experiments.

| Directive item | Built | Measured in | Missing |
|---|---|---|---|
| Continual learning, skills | skill library, new operations from repeated chains | G4, G7, G9 | longer invented operations |
| Reasoning, planning | typed program search, five competing modules | G1, G2, I9 | other domains: language, images, action |
| World model, causal reasoning | only in the older brain and toy experiments | not in this system | not integrated |
| Self-model | success and cost prediction per module, learned from records | C1, C2, C3 | it does not yet beat a plain success rate (C1) |
| Global workspace | shared partial programs, attention order, ignition | C7, C9, I1, I5 | gains from sharing are small |
| Recurrence | repeated passes | C8 | passes repeat work and hurt |
| Autobiography | SQLite history, restored state | C10, I7 | no consolidation |
| Metacognition | learned confidence, abstaining, second look | C4, C5, C6, I3 | weak doubt signals |
| Drives | learning-progress curiosity, surprise replay | G10, I4 | neither helped |
| Self-change | mutate the architecture, keep the Pareto front | I8 | overfits; does not rewrite source code |
| Integrated information, embodiment | no | no | not built |
| Consciousness | no claim | nothing here can measure it | no accepted test exists |

It is not AGI. It is not shown to be conscious. Claude is not used by this system.
The task maker, the operations, the module design and the neural network's input measurements were
written by hand (by Claude). The network's weights, skills, self-model and confidence are learned.

Results: [ace_experiments.md](ace_experiments.md).
