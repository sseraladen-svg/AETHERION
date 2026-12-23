"""Writes its own Python functions from examples, and reuses them in later ones.

It searches chains of small list operations (never arbitrary code). A program is accepted only if it
also gives the right answer on new inputs. Solved programs join a library and become single steps.

Usage: python -m aetherion.coder
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

# name -> Python expression over the list xs
BASE = {
    "double": "[x * 2 for x in xs]",
    "add_one": "[x + 1 for x in xs]",
    "negate": "[-x for x in xs]",
    "square": "[x * x for x in xs]",
    "reverse": "xs[::-1]",
    "sort": "sorted(xs)",
    "evens": "[x for x in xs if x % 2 == 0]",
    "positives": "[x for x in xs if x > 0]",
    "drop_first": "xs[1:]",
    "drop_last": "xs[:-1]",
    "running_sum": "[sum(xs[:i + 1]) for i in range(len(xs))]",
    "unique": "list(dict.fromkeys(xs))",
}


def define(name: str, body: str) -> str:
    return f"def {name}(xs):\n    return {body}\n"


def chain(name: str, steps: list[str]) -> str:
    lines = "".join(f"    xs = {step}(xs)\n" for step in steps)
    return f"def {name}(xs):\n{lines}    return xs\n"


def base_functions() -> dict:
    space = {}
    for name, body in BASE.items():
        exec(define(name, body), space)  # fixed, hand-written text only
    return {name: space[name] for name in BASE}


def run(steps, functions, values):
    for step in steps:
        values = functions[step](values)
    return values


def examples(steps, functions, rng, count):
    inputs = [[int(v) for v in rng.integers(-9, 10, rng.integers(3, 9))] for _ in range(count)]
    return [(i, run(steps, functions, i)) for i in inputs]


def search(shown, functions, max_length=8, budget=200000):
    """Shortest chain that fits every shown example, newest library entries first."""
    tried = 0
    names = list(functions)[::-1]
    for length in range(1, max_length + 1):
        for steps in product(names, repeat=length):
            tried += 1
            if tried > budget:
                return None, tried
            if all(run(steps, functions, i) == out for i, out in shown):
                return list(steps), tried
    return None, tried


# Each task is defined by hidden base steps. Later tasks build on earlier ones (chosen by hand).
TASKS = [
    ["double", "add_one"],
    ["evens", "square"],
    ["positives", "sort"],
    ["sort", "reverse"],
    ["evens", "square", "double", "add_one"],
    ["positives", "sort", "running_sum"],
    ["sort", "reverse", "drop_last", "unique"],
    ["double", "add_one", "positives", "sort"],
    ["evens", "square", "sort", "reverse"],
    ["positives", "sort", "running_sum", "double", "add_one"],
    ["evens", "square", "double", "add_one", "sort", "reverse"],
    ["negate", "positives", "sort", "reverse", "running_sum"],
]


def solve_all(reuse: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    truth = base_functions()
    library, results, code = base_functions(), [], []
    for number, hidden in enumerate(TASKS, 1):
        name = f"learned_{number}"
        steps, tried = search(examples(hidden, truth, rng, 6), library)
        correct = steps is not None and all(
            run(steps, library, i) == out for i, out in examples(hidden, truth, rng, 200))
        results.append({"task": name, "solved": correct, "tried": tried, "steps": steps if correct else None})
        if correct and reuse and len(steps) > 1:
            text = chain(name, steps)
            space = dict(library)
            exec(text, space)  # text is built only from known function names
            library[name] = space[name]
            code.append(text)
    return results, code


def main() -> None:
    with_library, code = solve_all(True)
    without, _ = solve_all(False)
    header = '"""Written by aetherion.coder. Do not edit by hand."""\n'
    parts = [define(n, b) for n, b in BASE.items()] + code
    Path(__file__).with_name("written.py").write_text(header + "\n\n" + "\n\n".join(parts), encoding="utf-8")
    lines = ["# Code written by AETHERION", "",
             f"Solved with reuse: {sum(r['solved'] for r in with_library)}/{len(TASKS)}. "
             f"Without reuse: {sum(r['solved'] for r in without)}/{len(TASKS)}.",
             f"Total programs tried: {sum(r['tried'] for r in with_library)} with reuse, "
             f"{sum(r['tried'] for r in without)} without.",
             "Same search budget. The tasks were chosen by hand so that later ones build on earlier ones,",
             "which favours reuse. A larger library also widens the search, which can lose a task.", "",
             "| Task | With reuse | Programs tried | Without reuse | Programs tried |", "|---|---|---|---|---|"]
    for a, b in zip(with_library, without):
        lines.append(f"| {a['task']} | {' -> '.join(a['steps']) if a['solved'] else 'not solved'} | {a['tried']} "
                     f"| {'solved' if b['solved'] else 'not solved'} | {b['tried']} |")
    Path("docs/coder.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
