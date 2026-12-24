# Partial view test

Sees only 3x3 cells. 500 unused worlds per kind, 60 steps each.

| World | with memory | without memory | map-drawing agent | random |
|---|---|---|---|---|
| maze | 99.0% | 99.0% | 100.0% | 47.2% |
| keydoor | 100.0% | 100.0% | 100.0% | 7.8% |
| moving | 99.2% | 99.4% | 100.0% | 51.6% |
| keydoor_moving (never trained) | 100.0% | 100.0% | 100.0% | 6.4% |

## Tighter step limits (added after seeing the table above)
Same trained brains, not retrained.

| Limit, agent | maze | keydoor | moving | keydoor_moving |
|---|---|---|---|---|
| 30, with memory | 96.2% | 99.6% | 97.6% | 100.0% |
| 30, without memory | 96.2% | 99.4% | 96.2% | 99.2% |
| 30, map-drawing | 99.8% | 100.0% | 99.8% | 100.0% |
| 16, with memory | 80.8% | 76.8% | 84.2% | 76.4% |
| 16, without memory | 80.6% | 68.2% | 80.2% | 66.4% |
| 16, map-drawing | 92.4% | 76.0% | 91.0% | 76.4% |

One training run per version, so treat small differences as noise. The limits were chosen after the
first test showed no difference.
