# Self-modification run

Rules tried: 61. Kept: 0. Rejected: 61.
Passed the first test but failed on unseen mazes: 0.
Final rule against the starting rule on 20 more mazes: +0.00 goals (95% lower bound +0.00).

## Final rule
```python
def rule(depth, dist):
    return (depth + dist)
```

## Accepted changes


## Control: start from a weak rule (`depth` only)

Kept 3 of 67 changes. It ended at `(dist + min(((depth + 1) - 1), max(3, depth)))`, +8.55 goals over the weak rule on 20 more mazes (95% lower bound +6.92).
- attempt 8: `(dist + min(3, (1 + (3 - 2))))` (+8.25 on unseen mazes)
- attempt 25: `(dist + min(((depth + 1) - 1), (1 + (3 - 2))))` (+1.00 on unseen mazes)
- attempt 28: `(dist + min(((depth + 1) - 1), max(3, depth)))` (+1.35 on unseen mazes)
