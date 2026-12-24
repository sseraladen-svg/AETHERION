"""Specialist solvers. Each one reads the task and the workspace, and posts matching programs or partial ones."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dsl import B, CONSTANTS, I, L, OPS, X, run, size, type_of


@dataclass
class Result:
    matches: list = field(default_factory=list)   # programs that fit every shown example
    partials: list = field(default_factory=list)  # (similarity, program) near misses
    cost: int = 0                                 # candidate evaluations used


def similarity(values, target):
    score = 0.0
    for v, t in zip(values, target):
        if v == t:
            score += 1
        elif isinstance(t, tuple) and isinstance(v, tuple) and t:
            score += 0.8 * len(set(v) & set(t)) / max(len(set(v) | set(t)), 1) + 0.2 * (len(v) == len(t))
        elif type(t) is int and type(v) is int:
            score += 0.5 / (1 + abs(v - t))
    return score / len(target)


def enumerate_programs(task, budget, ops, extra, leaves=(), prune=True, max_size=9, cache=None):
    """Bottom-up search, smallest programs first. prune drops programs that behave like an earlier one."""
    inputs = [x for x, _ in task["shown"]]
    target = tuple(y for _, y in task["shown"])
    out_type, in_type = type_of(target[0]), type_of(inputs[0])
    result, seen = Result(), set()
    bank = {1: {I: [], L: [], B: []}}
    near = []

    def offer(level, expr, kind, values):
        if prune:
            key = (kind, values)
            if key in seen:
                return
            seen.add(key)
        level[kind].append((expr, values))
        if kind == out_type:
            if values == target:
                result.matches.append(expr)
            elif expr[0] not in ("x", "c"):
                score = similarity(values, target)
                if score > 0.25:
                    near.append((score, expr))

    offer(bank[1], X, in_type, tuple(inputs))
    for c in CONSTANTS:
        offer(bank[1], ("c", c), I, (c,) * len(inputs))
    for expr in leaves:  # programs broadcast by the workspace become single building blocks
        values = tuple(run(expr, x, extra) for x in inputs)
        result.cost += 1
        if None not in values:
            offer(bank[1], expr, type_of(values[0]), values)

    signatures = [(n, OPS[n][0], OPS[n][1], OPS[n][2]) for n in ops if n in OPS]
    signatures += [(n, extra[n][0], extra[n][1], None) for n in ops if n in extra]

    def apply(name, fn, columns):
        values = []
        for args in zip(*columns):
            v = fn(*args) if fn else run(extra[name][2], args[0], extra)
            if v is None:
                return None
            values.append(v)
        return tuple(values)

    for s in range(2, max_size + 1):
        if result.matches:
            break  # finish no further size once something fits
        level = {I: [], L: [], B: []}
        bank[s] = level
        for name, arg_types, out, fn in signatures:
            if len(arg_types) == 1:
                for expr, vals in bank[s - 1][arg_types[0]]:
                    if result.cost >= budget:
                        break
                    result.cost += 1
                    values = apply(name, fn, (vals,))
                    if values is not None:
                        offer(level, (name, expr), out, values)
            else:
                for a in range(1, s - 1):
                    for left, lv in bank[a][arg_types[0]]:
                        if result.cost >= budget:
                            break
                        for right, rv in bank[s - 1 - a][arg_types[1]]:
                            if result.cost >= budget:
                                break
                            result.cost += 1
                            values = apply(name, fn, (lv, rv))
                            if values is not None:
                                offer(level, (name, left, right), out, values)
        if result.cost >= budget:
            break
    near.sort(key=lambda p: (-p[0], size(p[1])))
    result.partials = near[:4]
    result.matches = result.matches[:8]
    return result


def random_programs(task, budget, ops, extra, rng):
    """Baseline: sample programs at random until one fits."""
    from .dsl import random_expr, uses_input

    target = [y for _, y in task["shown"]]
    in_type, out_type = type_of(task["shown"][0][0]), type_of(target[0])
    result = Result()
    while result.cost < budget:
        result.cost += 1
        expr = random_expr(rng, out_type, in_type, int(rng.integers(1, 4)))
        if expr is None or not uses_input(expr):
            continue
        if all(run(expr, x) == y for x, y in task["shown"]):
            result.matches.append(expr)
            break
    return result


def recall(task, memory, extra, budget):
    """Episodic memory: try programs that solved earlier tasks, newest first."""
    result, near = Result(), []
    target = tuple(y for _, y in task["shown"])
    for expr in memory[::-1]:
        if result.cost >= budget or len(result.matches) >= 4:
            break
        result.cost += 1
        values = tuple(run(expr, x, extra) for x, _ in task["shown"])
        if None in values or type_of(values[0]) != type_of(target[0]):
            continue
        if values == target:
            result.matches.append(expr)
        else:
            score = similarity(values, target)
            if score > 0.25:
                near.append((score, expr))
    result.partials = sorted(near, key=lambda p: -p[0])[:4]
    return result


def numeric(task, leaves, extra, budget):
    """Fits integer answers as a*f + b*g + c over simple measurements of the input."""
    result = Result()
    if type(task["shown"][0][1]) is not int:
        return result
    if type_of(task["shown"][0][0]) == I:
        features = [X, ("square", X)]
    else:
        features = [(n, X) for n in ("length", "sum", "max", "min", "first", "last")]
    features += [p for p in leaves]
    columns = []
    for expr in features:
        values = [run(expr, x, extra) for x, _ in task["shown"]]
        if all(type(v) is int for v in values):
            columns.append((expr, np.array(values, float)))
    y = np.array([y for _, y in task["shown"]], float)
    for i, (f, a) in enumerate(columns):
        for g, b in columns[i:]:
            if result.cost >= budget:
                return result
            result.cost += 1
            design = np.stack([a, b, np.ones_like(a)], 1)
            coef = np.round(np.linalg.lstsq(design, y, rcond=None)[0])
            if np.array_equal(design @ coef, y) and np.abs(coef).max() <= 20:
                expr = None
                for k, part in zip(coef[:2].astype(int), (f, g)):
                    if k == 0:
                        continue
                    term = part if k == 1 else ("mul", ("c", int(k)), part)
                    expr = term if expr is None else ("add", expr, term)
                c = int(coef[2])
                if expr is not None:
                    result.matches.append(expr if c == 0 else ("add", expr, ("c", c)))
                    return result
    return result
