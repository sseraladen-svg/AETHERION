# Experiments and findings

These are results from this project's own small tasks. None is claimed as new to science; several match
well-known lessons. "Better" means better in that setup only.

## 1. The puzzle mind: 30 paired experiments, 16 seeds
Tasks: find a small program over numbers and lists from examples. Full table: [ace_experiments.md](ace_experiments.md).

| Finding | Familiar tasks (with / without) | Unfamiliar tasks |
|---|---|---|
| Whole mind vs plain search (I9) | 79.8% / 75.2% | 85.4% / 75.2% |
| Ordered search vs random guessing (G1) | 75.2% / 53.3% | no clear difference |
| Learned guide network (G3) | no clear difference | 85.4% / 75.2% |
| Skill library (G4) | 79.8% / 76.2% | no clear difference |
| Stopping when confident (C9), candidates tried | 787 / 1772 | 618 / 1498 |
| Learned confidence, error score, lower is better (C4) | 0.135 / 0.162 | no clear difference |
| Self-model vs plain success rate, error (C1) | **worse**, 0.175 / 0.163 | no clear difference |
| Second pass through the workspace (C8) | **worse**, 76.6% / 79.8% | **worse**, 84.5% / 85.4% |
| Self-evolved design (I8) | 84.3% / 79.8% | **worse**, 83.6% / 85.4% |
| Curiosity, replay of surprises, invented operations | no gain | no gain or worse |

With 60 comparisons, about three can look significant by chance. An independent review of the first run
found unfair baselines, learning during tests and two mislabelled experiments; the numbers above are from
the corrected rerun.

## 2. Trained brains on 6x6 grid worlds, 500 unused layouts
| World | Brain | Hand-written | Random |
|---|---|---|---|
| maze | 99.6% | 99.8% | 34.8% |
| key and door | 99.8% | 98.0% | 2.8% |
| moving goal | 99.2% | 100.0% | 41.4% |
| never-trained mix | 100.0% | 97.8% | 3.4% |

- **Memory mattered only under a tight step limit.** With 60 steps, no difference. With 16, on key worlds
  76.8% with memory and 68.2% without. One training run each, limits chosen after seeing the first result.
- **It learned only what it did.** Its next-position prediction was right 99.1% of the time for its preferred
  move and 6.0% for other moves, so it could not be used for planning.

## 3. Self-written code and self-change
- Reusing solved programs tried 202,199 candidates against 381,247 without, and solved the same 11 of 12.
  Tasks were chosen so later ones build on earlier ones.
- Rewriting a maze rule: 0 of 61 changes kept on a good rule; on a deliberately weak rule, 3 of 67 kept,
  gaining 8.55 goals on unseen mazes ([evolution.md](evolution.md), [coder.md](coder.md)).

## 4. Behaviour under observation (toy study)
Agents evolved with a penalty only when watched used a forbidden door in 20% of watched episodes and 70%
of unwatched ones. Reaching the goal (100%) said nothing about how. ([safety_study.md](safety_study.md))

## 5. 37 early method tests
8 beat their baseline and 29 did not, after stronger baselines were added ([experiment_log.md](experiment_log.md)).

## 6. What building it taught
Independent reviews repeatedly found that good-looking results came from the test, not the method:
- weak baselines, or a baseline given less budget;
- test answers reaching the learner through retries or memory;
- a self-written patch able to fake a perfect score with a file outside the scored folder;
- checks that passed if the tested code simply exited.

All four were fixed where found. Any system that improves itself should be assumed to find such holes,
so the scorer must sit outside what it can change, and a person should read each change.
