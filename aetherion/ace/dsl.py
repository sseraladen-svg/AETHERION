"""A small typed language for programs, and random task generation. Nothing here runs arbitrary code."""
from __future__ import annotations

import numpy as np

I, L, B = "int", "list", "bool"


def _num(v):
    return v if v is not None and -10**6 <= v <= 10**6 else None


def _lst(v):
    return tuple(v) if v is not None and len(v) <= 30 and all(-10**6 <= a <= 10**6 for a in v) else None


def _sums(a):
    total, out = 0, []
    for v in a:
        total += v
        out.append(total)
    return out


# name: (argument types, result type, function). Functions return None when undefined.
OPS = {
    "reverse": ((L,), L, lambda a: a[::-1]),
    "sort": ((L,), L, lambda a: tuple(sorted(a))),
    "unique": ((L,), L, lambda a: tuple(dict.fromkeys(a))),
    "tail": ((L,), L, lambda a: a[1:]),
    "init": ((L,), L, lambda a: a[:-1]),
    "evens": ((L,), L, lambda a: tuple(v for v in a if v % 2 == 0)),
    "odds": ((L,), L, lambda a: tuple(v for v in a if v % 2)),
    "positives": ((L,), L, lambda a: tuple(v for v in a if v > 0)),
    "negatives": ((L,), L, lambda a: tuple(v for v in a if v < 0)),
    "double": ((L,), L, lambda a: _lst([v * 2 for v in a])),
    "inc_all": ((L,), L, lambda a: _lst([v + 1 for v in a])),
    "negate_all": ((L,), L, lambda a: tuple(-v for v in a)),
    "square_all": ((L,), L, lambda a: _lst([v * v for v in a])),
    "abs_all": ((L,), L, lambda a: tuple(abs(v) for v in a)),
    "cumsum": ((L,), L, lambda a: _lst(_sums(a))),
    "diffs": ((L,), L, lambda a: tuple(y - x for x, y in zip(a, a[1:]))),
    "sum": ((L,), I, lambda a: _num(sum(a))),
    "length": ((L,), I, len),
    "max": ((L,), I, lambda a: max(a) if a else None),
    "min": ((L,), I, lambda a: min(a) if a else None),
    "first": ((L,), I, lambda a: a[0] if a else None),
    "last": ((L,), I, lambda a: a[-1] if a else None),
    "inc": ((I,), I, lambda a: _num(a + 1)),
    "dec": ((I,), I, lambda a: _num(a - 1)),
    "twice": ((I,), I, lambda a: _num(a * 2)),
    "square": ((I,), I, lambda a: _num(a * a)),
    "half": ((I,), I, lambda a: a // 2),
    "neg": ((I,), I, lambda a: -a),
    "range": ((I,), L, lambda a: tuple(range(a)) if 0 <= a <= 30 else None),
    "is_even": ((I,), B, lambda a: a % 2 == 0),
    "is_positive": ((I,), B, lambda a: a > 0),
    "is_sorted": ((L,), B, lambda a: list(a) == sorted(a)),
    "add": ((I, I), I, lambda a, b: _num(a + b)),
    "sub": ((I, I), I, lambda a, b: _num(a - b)),
    "mul": ((I, I), I, lambda a, b: _num(a * b)),
    "mod": ((I, I), I, lambda a, b: a % b if b > 0 else None),
    "greater": ((I, I), B, lambda a, b: a > b),
    "take": ((I, L), L, lambda n, a: a[:n] if n >= 0 else None),
    "drop": ((I, L), L, lambda n, a: a[n:] if n >= 0 else None),
    "add_each": ((I, L), L, lambda n, a: _lst([v + n for v in a])),
    "times_each": ((I, L), L, lambda n, a: _lst([v * n for v in a])),
    "above": ((I, L), L, lambda n, a: tuple(v for v in a if v > n)),
    "concat": ((L, L), L, lambda a, b: _lst(a + b)),
}
CONSTANTS = (0, 1, 2, 3)
X = ("x",)


def freeze(v):
    return tuple(v) if isinstance(v, (list, tuple)) else v


def type_of(v):
    return B if isinstance(v, bool) else I if isinstance(v, int) else L


def run(expr, x, extra=()):
    """Value of an expression for one input; None if undefined. extra: learned ops {name: (types, out, expr)}."""
    head = expr[0]
    if head == "x":
        return x
    if head == "c":
        return expr[1]
    args = [run(a, x, extra) for a in expr[1:]]
    if any(a is None for a in args):
        return None
    if head not in OPS:
        return run(extra[head][2], args[0], extra)
    try:
        return OPS[head][2](*args)
    except (TypeError, IndexError):  # a program written for one kind of input, tried on another
        return None


def expand(expr, extra):
    """Replace learned ops by their definitions, so a program stands on its own."""
    if expr[0] in ("x", "c"):
        return expr
    args = [expand(a, extra) for a in expr[1:]]
    if expr[0] in OPS:
        return (expr[0], *args)
    return substitute(expand(extra[expr[0]][2], extra), args[0])


def substitute(body, arg):
    if body[0] == "x":
        return arg
    if body[0] == "c":
        return body
    return (body[0], *[substitute(a, arg) for a in body[1:]])


def size(expr):
    return 1 if expr[0] in ("x", "c") else 1 + sum(size(a) for a in expr[1:])


def used_ops(expr):
    if expr[0] in ("x", "c"):
        return set()
    return {expr[0]}.union(*[used_ops(a) for a in expr[1:]])


def show(expr):
    if expr[0] == "x":
        return "x"
    if expr[0] == "c":
        return str(expr[1])
    return f"{expr[0]}({', '.join(show(a) for a in expr[1:])})"


def sample_input(rng, kind):
    if kind == I:
        return int(rng.integers(-6, 13))
    return tuple(int(v) for v in rng.integers(-9, 10, rng.integers(3, 8)))


def random_expr(rng, out, in_type, depth):
    leaves = ([X] if out == in_type else []) + ([("c", int(rng.choice(CONSTANTS[1:])))] if out == I else [])
    if depth <= 0 and leaves:
        return leaves[rng.integers(len(leaves))]
    names = [n for n, (_, o, _f) in OPS.items() if o == out]
    name = names[rng.integers(len(names))]
    args = OPS[name][0]
    if depth <= 0 and any(a not in (I, in_type) for a in args):
        return None
    built = [random_expr(rng, a, in_type, depth - 1 if i == len(args) - 1 else max(0, depth - 2))
             for i, a in enumerate(args)]
    return None if any(b is None for b in built) else (name, *built)


def uses_input(expr):
    return expr[0] == "x" or (expr[0] != "c" and any(uses_input(a) for a in expr[1:]))


def make_task(expr, in_type, rng, family, shown=4, hidden=12):
    """Examples of a hidden program. Returns None if the task is trivial or mostly undefined."""
    pairs = []
    for _ in range(80):
        x = sample_input(rng, in_type)
        y = run(expr, x)
        if y is not None:
            pairs.append((x, y))
        if len(pairs) == shown + hidden:
            break
    if len(pairs) < shown + hidden:
        return None
    outputs = [y for _, y in pairs]
    if len(set(outputs)) < 2 or len(set(outputs[:shown])) < 2 or all(y == x for x, y in pairs):
        return None
    return {"family": family, "shown": pairs[:shown], "hidden": pairs[shown:], "truth": show(expr)}


def motifs(seed, count=4):
    """Reusable list-to-list building blocks that the tasks of one 'world' share."""
    rng = np.random.default_rng(seed + 9000)
    names = [n for n, (a, o, _f) in OPS.items() if a == (L,) and o == L]
    out = []
    while len(out) < count:
        a, b = rng.choice(names, 2, replace=False)
        out.append((str(b), (str(a), X)))
    return out


def stream(seed, count, world=None, shown=4):
    """Random tasks. With a world seed, about three quarters of them are built around that world's motifs."""
    rng = np.random.default_rng(seed)
    blocks = motifs(world) if world is not None else []
    tasks = []
    while len(tasks) < count:
        in_type = L if rng.random() < 0.85 else I
        out = (L, I, B)[rng.choice(3, p=(0.55, 0.35, 0.10))]
        family = f"{in_type}>{out}"
        if blocks and in_type == L and out != B and rng.random() < 0.75:
            k = int(rng.integers(len(blocks)))
            wrappers = [n for n, (a, o, _f) in OPS.items() if a == (L,) and o == out]
            expr = (wrappers[rng.integers(len(wrappers))], blocks[k])
            family = f"motif{k}>{out}"
        else:
            expr = random_expr(rng, out, in_type, int(rng.integers(1, 4)))
        if expr is None or not uses_input(expr):
            continue
        task = make_task(expr, in_type, rng, family, shown=shown)
        if task:
            tasks.append(task)
    return tasks
