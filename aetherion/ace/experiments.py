"""Thirty paired experiments on the unified mind. Every number in the report comes from these runs.

Usage: python -m aetherion.ace.experiments
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .brain import Guide
from .dsl import stream
from .mind import MODULES, Config, Mind

SEEDS = range(16)
T975 = 2.131  # 95% two-sided t value for 16 seeds
WARM, TEST = 60, 60


def without(*names):
    return tuple(m for m in MODULES if m not in names)


def auroc(conf, correct):
    pos, neg = conf[correct == 1], conf[correct == 0]
    if not len(pos) or not len(neg):
        return 0.5
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def measure(episodes, warm):
    e = episodes
    correct = np.array([float(x["correct"]) for x in e])
    conf = np.array([x["confidence"] for x in e])
    predicted = np.array([x["predicted"] for x in e])
    cost = np.array([x["cost"] for x in e], float)
    base_rate = np.mean([x["correct"] for x in warm]) if warm else 0.5
    base_cost = np.mean([x["cost"] for x in warm]) if warm else 2000
    answered = np.array([x["answered"] for x in e])
    found = np.array([x["program"] is not None for x in e])
    return {
        "solve": float(np.mean([x["solved"] for x in e])),
        "cost": float(cost.mean()),
        "brier_self": float(np.mean((predicted - correct) ** 2)),
        "brier_base": float(np.mean((base_rate - correct) ** 2)),
        "cost_error": float(np.mean([abs(x["predicted_cost"] - x["cost"]) for x in e])),
        "cost_error_base": float(np.abs(base_cost - cost).mean()),
        "brier_conf": float(np.mean((conf - correct) ** 2)),
        "brier_sure": float(np.mean((found - correct) ** 2)),
        "auroc": auroc(conf, correct),
        "selective": float(correct[answered].mean()) if answered.any() else 0.0,
        "answered_right": float(correct[found].mean()) if found.any() else 0.0,
        "flags": [int(x["solved"]) for x in e],
    }


def run_one(job):
    overrides, protocol, seed, weights = job
    config = replace(Config(), **dict(overrides))
    guide = Guide(weights)
    mind = Mind(config, guide, seed=seed)
    world = seed
    practice_world = seed + 500 if protocol == "unrelated" else world
    pool = stream(1000 + seed, WARM * 2 if config.curiosity else WARM, world=practice_world)
    mind.practise(pool, WARM)
    warm = mind.episodes[:]
    if protocol in ("retention",):
        mind.practise(stream(3000 + seed, WARM, world=seed + 500), WARM)
    if protocol in ("restart", "amnesia", "skills_only"):
        state = json.loads(json.dumps(mind.state()))
        mind = Mind(config, guide, seed=seed)
        if protocol == "restart":
            mind.restore(state)
        elif protocol == "skills_only":
            fresh = mind.state()
            fresh.update(skills=state["skills"], uses=state["uses"], born=state["born"], memory=state["memory"])
            mind.restore(json.loads(json.dumps(fresh)))
    out = {}
    for name, test in (("familiar", stream(2000 + seed, TEST, world=world)),
                       ("unfamiliar", stream(4000 + seed, TEST))):
        twin = Mind(config, guide, seed=seed)
        twin.restore(json.loads(json.dumps(mind.state())))
        results = [twin.solve(t, learn=False) for t in test]  # nothing is learned from test tasks
        out[name] = measure(results, warm)
    return out


# id, title, hypothesis, variant(overrides, protocol), baseline(overrides, protocol), metric, baseline metric,
# +1 if higher is better. Metric None means the same as the variant's.
def E(i, title, hypothesis, variant=None, baseline=None, metric="solve", base_metric=None, sign=1,
      vp="std", bp="std"):
    return (i, title, hypothesis, (variant or {}, vp), (baseline or {}, bp), metric, base_metric or metric, sign)


EXPERIMENTS = [
    # General intelligence
    E("G1", "Ordered search", "Smallest-first search solves more than random program guessing",
      baseline={"search": "random", "modules": ("synth",)}, variant={"modules": ("synth",)}),
    E("G2", "Behaviour pruning", "Dropping programs that behave alike lets the same budget go further",
      {"modules": ("synth",)}, {"modules": ("synth",), "prune": False}),
    E("G3", "Learned guide", "A network trained on self-made tasks picks operations that solve more",
      {}, {"modules": without("guided")}),
    E("G4", "Skill library", "Keeping solved programs as new operations helps later tasks",
      {}, {"modules": without("skills"), "abstraction": False}),
    E("G5", "Episodic recall", "Trying past solutions first lowers the search cost",
      {}, {"modules": without("recall")}, "cost", sign=-1),
    E("G6", "Number fitting", "A separate method for number answers adds solves",
      {}, {"modules": without("numeric")}),
    E("G7", "Inventing operations", "Turning repeated two-step chains into operations solves more",
      {}, {"abstraction": False}),
    E("G8", "Transfer", "Practice on related tasks helps more than practice on unrelated ones",
      {}, {}, vp="std", bp="unrelated"),
    E("G9", "Retention", "Evicting the least used skill keeps old ability better than evicting the oldest",
      {"skill_limit": 8}, {"skill_limit": 8, "eviction": "oldest"}, vp="retention", bp="retention"),
    E("G10", "Curiosity", "Picking 60 of 120 practice tasks by learning progress beats taking the first 60",
      {"curiosity": True}, {}),
    # Functions that some consciousness theories link to it
    E("C1", "Self-prediction", "The self-model predicts its own success better than its average success rate",
      metric="brier_self", base_metric="brier_base", sign=-1),
    E("C2", "Learning self-model", "A self-model that learns predicts better than one that never learns",
      {}, {"learn_self": False}, "brier_self", sign=-1),
    E("C3", "Predicting own effort", "The self-model predicts its search cost better than the average practice cost",
      metric="cost_error", base_metric="cost_error_base", sign=-1),
    E("C4", "Calibrated confidence", "Learned confidence is closer to the truth than 'it fits, so it is right'",
      metric="brier_conf", base_metric="brier_sure", sign=-1),
    E("C5", "Knowing when not to answer", "Withholding low-confidence answers raises accuracy of given answers",
      {"abstain": 0.5}, metric="selective", base_metric="answered_right"),
    E("C6", "Noticing disagreement", "Disagreement between fitting programs is a useful doubt signal",
      {}, {"agreement": False}, "auroc"),
    E("C7", "Shared workspace", "Modules sharing partial results solve more than isolated modules",
      {}, {"broadcast": False}),
    E("C8", "Recurrence", "Two passes through the workspace beat one pass with the same budget",
      {"cycles": 2}, {}),
    E("C9", "Ignition", "Stopping on a confident answer saves work",
      {}, {"ignition": 2.0}, "cost", sign=-1),
    E("C10", "Continuity", "Reloading its saved history beats starting blank",
      vp="restart", bp="amnesia"),
    # Both together
    E("I1", "Self-directed attention", "Ordering modules by the self-model lowers cost",
      {}, {"attention": "fixed"}, "cost", sign=-1),
    E("I2", "Self-directed budget", "Giving more budget where success is predicted solves more",
      {}, {"allocation": "equal"}),
    E("I3", "Second look", "Doubling the budget only when unsure costs less than always doubling it",
      {"second_look": True}, {"budget": 8000}, "cost", sign=-1),
    E("I4", "Learning from surprise", "Practising again where the self-prediction failed helps",
      {"replay": True}, {}),
    E("I5", "Workspace with skills", "With skills present, sharing still adds solves",
      {"modules": ("skills", "synth")}, {"modules": ("skills", "synth"), "broadcast": False}),
    E("I6", "Workspace with guide", "The guide gains from partial results shared by other modules",
      {"modules": ("numeric", "guided")}, {"modules": ("numeric", "guided"), "broadcast": False}),
    E("I7", "Remembered self", "Restoring the self-model and confidence adds to restoring skills alone",
      vp="restart", bp="skills_only"),
    E("I8", "Evolved architecture", "An architecture found by self-change beats the hand-set one",
      {"__evolved__": True}, {}),
    E("I9", "Whole mind", "All mechanisms together solve more than the bare searcher",
      {}, {"modules": ("synth",), "attention": "fixed", "allocation": "equal",
           "abstraction": False}),
    E("I10", "Self-monitoring", "Self-model and confidence together add solves",
      {}, {"attention": "fixed", "allocation": "equal", "learn_self": False, "ignition": 2.0}),
]


def key(side):
    overrides, protocol = side
    return (tuple(sorted(overrides.items())), protocol)


def compare(a, b, sign):
    diff = (np.array(a) - np.array(b)) * sign
    half = T975 * diff.std(ddof=1) / np.sqrt(len(diff))
    mean = diff.mean()
    verdict = "better" if mean - half > 0 else "worse" if mean + half < 0 else "no clear difference"
    return float(mean), float(half), verdict


def main(evolved=None):
    from .evolve import evolve

    guide = Guide().train()
    weights = [a.tolist() for a in guide.w]
    history = evolve(weights)
    evolved = history["best"]
    experiments = []
    for exp in EXPERIMENTS:
        i, title, hyp, variant, baseline, metric, base_metric, sign = exp
        if "__evolved__" in variant[0]:
            variant = (evolved, variant[1])
        experiments.append((i, title, hyp, variant, baseline, metric, base_metric, sign))
    sides = {key(s): s for e in experiments for s in (e[3], e[4])}
    jobs = [(k, seed) for k in sides for seed in SEEDS]
    with ProcessPoolExecutor() as pool:
        outputs = list(pool.map(run_one, [(k[0], k[1], seed, weights) for k, seed in jobs], chunksize=2))
    runs = dict(zip(jobs, outputs))
    report = []
    for i, title, hyp, variant, baseline, metric, base_metric, sign in experiments:
        entry = {"id": i, "title": title, "hypothesis": hyp, "metric": metric, "higher_is_better": sign > 0,
                 "variant": {"changes": variant[0], "protocol": variant[1]},
                 "baseline": {"changes": baseline[0], "protocol": baseline[1], "metric": base_metric}}
        for test in ("familiar", "unfamiliar"):
            a = [runs[key(variant), s][test] for s in SEEDS]
            b = [runs[key(baseline), s][test] for s in SEEDS]
            gain, half, verdict = compare([r[metric] for r in a], [r[base_metric] for r in b], sign)
            flags = [(x, y) for r, q in zip(a, b) for x, y in zip(r["flags"], q["flags"])]
            entry[test] = {"variant": float(np.mean([r[metric] for r in a])),
                           "baseline": float(np.mean([r[base_metric] for r in b])),
                           "gain": gain, "ci95": half, "verdict": verdict,
                           "only_variant": sum(x and not y for x, y in flags),
                           "only_baseline": sum(y and not x for x, y in flags), "tasks": len(flags),
                           "solve": [float(np.mean([r["solve"] for r in g])) for g in (a, b)],
                           "cost": [float(np.mean([r["cost"] for r in g])) for g in (a, b)]}
        report.append(entry)
    out = {"seeds": len(SEEDS), "practice_tasks": WARM, "test_tasks": TEST, "experiments": report,
           "evolution": history}
    Path("docs/ace_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_report(out)


def write_report(out):
    from .notes import NEXT

    lines = ["# Unified mind: 30 experiments", "",
             f"{out['seeds']} seeds, {out['practice_tasks']} practice and {out['test_tasks']} test tasks per seed. "
             "Gain is variant minus baseline in the helpful direction, with a 95% interval over seeds.",
             "With 60 comparisons (30 experiments on two test sets), about three may look significant by chance.",
             "Tasks are small programs over numbers and lists, generated by the system's own task maker.",
             "During practice the mind learns from checked answers. On test tasks it learns nothing.",
             "None of this measures subjective experience.", "",
             "| ID | Experiment | Metric | Familiar: variant / baseline | Verdict | Unfamiliar: variant / baseline | Verdict |",
             "|---|---|---|---|---|---|---|"]
    for e in out["experiments"]:
        a, b = e["familiar"], e["unfamiliar"]
        lines.append(f"| {e['id']} | {e['title']} | {e['metric']} | {a['variant']:.3f} / {a['baseline']:.3f} "
                     f"| {a['verdict']} | {b['variant']:.3f} / {b['baseline']:.3f} | {b['verdict']} |")
    lines += ["", "## Details", ""]
    for e in out["experiments"]:
        a, b = e["familiar"], e["unfamiliar"]
        lines += [f"### {e['id']} {e['title']}", f"- Hypothesis: {e['hypothesis']}.",
                  f"- Variant: `{e['variant']['changes'] or 'default mind'}`, protocol {e['variant']['protocol']}.",
                  f"- Baseline: `{e['baseline']['changes'] or 'default mind'}`, protocol "
                  f"{e['baseline']['protocol']}, metric {e['baseline']['metric']}.",
                  f"- Familiar: gain {a['gain']:+.3f} ± {a['ci95']:.3f} ({a['verdict']}). Unfamiliar: gain "
                  f"{b['gain']:+.3f} ± {b['ci95']:.3f} ({b['verdict']}).",
                  f"- Task by task (familiar): only the variant solved {a['only_variant']}, only the baseline "
                  f"solved {a['only_baseline']}, of {a['tasks']}.",
                  f"- Familiar solve rate {a['solve'][0]:.3f} / {a['solve'][1]:.3f}, candidates tried "
                  f"{a['cost'][0]:.0f} / {a['cost'][1]:.0f} (variant / baseline).",
                  f"- Next: {NEXT[e['id']]}", ""]
    Path("docs/ace_experiments.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:39]))


if __name__ == "__main__":
    main()
