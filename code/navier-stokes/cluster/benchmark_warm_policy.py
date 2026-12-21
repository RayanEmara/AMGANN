"""Train a velocity policy on warm solves and evaluate on predeclared full Navier–Stokes cases."""
import argparse
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_selector import VelocitySelector, features, train
from ns_amg.fem import Config, simulate
from ns_amg.linear import AMGSolver, BoomerChoice, SolverChoice
from ns_amg.pipeline import CANDIDATES, new_directory, write_json

ACTIONS = [SolverChoice(theta=t) for t in CANDIDATES] + [SolverChoice("jacobi")]
BASE = CANDIDATES.index(0.5)
TRAIN = [(n, nu) for n in (24, 40, 64) for nu in (0.001, 0.01, 0.1, 1.0)]
TEST = [(32, 0.002), (32, 0.35), (56, 0.002), (56, 0.35), (96, 0.05)]
MODES = ("fixed", "jacobi", "rule", "ann")


def config(n, nu, steps):
    return Config(cells=n, viscosity=nu, dt=0.0003, steps=steps, warm_start=True)


def replay(matrix, rhs_sequence, choice, rtol, components=2, *, backend="petsc-cuda"):
    start = perf_counter()
    solver = AMGSolver(matrix, choice.theta, backend, rtol, preconditioner=choice.preconditioner,
                       hierarchy_choice=choice if isinstance(choice, BoomerChoice) else None)
    # Predict each component's iterate from this candidate's own solution history.
    histories = [[] for _ in range(components)]
    try:
        for i, rhs in enumerate(rhs_sequence):
            history = histories[i % components]
            guess = None
            if len(history) == 2:
                guess = 2 * history[1] - history[0]
            elif history:
                guess = history[0]
            solution = solver.solve(rhs, initial_guess=guess)
            history.append(solution)
            if len(history) > 2:
                history.pop(0)
    finally:
        solver.close()
    return perf_counter() - start


def collect(out, steps, *, cases=TRAIN, dt=0.0003):
    records = []
    rng = np.random.default_rng(27)
    for n, nu in cases:
        case = Config(cells=n, viscosity=nu, steps=steps, dt=dt, warm_start=True)
        _, _, (matrices, rhs) = simulate(case, "petsc-cuda", capture=True)
        matrix = matrices["velocity"]
        samples = [[] for _ in ACTIONS]
        for rep in range(4):
            for idx in rng.permutation(len(ACTIONS)):
                elapsed = replay(matrix, rhs["velocity"], ACTIONS[idx], case.rtol)
                if rep:  # one full warm-up replay for each choice
                    samples[idx].append(elapsed)
        costs = np.median(samples, axis=1)
        records.append({"config": asdict(case), "split": "train", "features": features(matrix).tolist(),
                        "seconds": samples, "cost_ratio": (costs / costs[BASE]).tolist()})
        write_json(out / "labels.json", records)
        print("labels", n, nu, "best", int(costs.argmin()), flush=True)
    return records


def fit_rule(records):
    # Best single split of the off-diagonal/diagonal ratio on training labels.
    x = np.array([r["features"][1] for r in records])
    costs = np.array([r["cost_ratio"] for r in records])
    best = int(costs.mean(axis=0).argmin())
    best_loss, rule = costs[:, best].mean(), (0., best, best)
    values = np.unique(x)
    for cut in (values[:-1] + values[1:]) / 2:
        left = x <= cut
        lo, hi = int(costs[left].mean(axis=0).argmin()), int(costs[~left].mean(axis=0).argmin())
        loss = (costs[left, lo].sum() + costs[~left, hi].sum()) / len(costs)
        if loss < best_loss:
            best_loss, rule = loss, (float(cut), lo, hi)
    return rule


def compare(case, path, rule, rng, out, modes_to_test=MODES, *, previous_model=None, blocks=2):
    def simple(matrix, role, horizon):
        if role == "pressure":
            return 0.5
        cut, lo, hi = rule
        return ACTIONS[lo if features(matrix)[1] <= cut else hi]

    def run(mode):
        start = perf_counter()
        if mode == "ann":
            selector = VelocitySelector(path)
        elif mode == "previous_ann":
            selector = VelocitySelector(previous_model)
        elif mode == "rule":
            selector = simple
        elif mode == "jacobi":
            selector = lambda matrix, role, horizon: ACTIONS[-1] if role == "velocity" else 0.5
        else:
            selector = None
        report, fields, _ = simulate(case, "petsc-cuda", selector)
        return {"seconds": perf_counter() - start, "linear": report["linear"],
                "selection_seconds": report["selection_seconds"]}, fields

    for mode in modes_to_test:
        run(mode)
    rounds = []
    if len(modes_to_test) == 3:
        orders = list(permutations(modes_to_test))
        rng.shuffle(orders)
    else:
        orders = []
        for _ in range(blocks):
            modes = rng.permutation(modes_to_test)
            for offset in rng.permutation(4):
                orders.append([str(modes[(offset + j) % 4]) for j in (0, 1, 3, 2)])
    for order in orders:
        runs, fields = {}, {}
        for mode in order:
            runs[mode], fields[mode] = run(mode)
        for mode in order:
            diffs = {k: float(np.max(np.abs(fields[mode][k] - fields["fixed"][k]))) for k in ("u", "v", "p")}
            if not np.all(np.isfinite(list(diffs.values()))) or max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
                raise RuntimeError(f"Field mismatch for {case}, {mode}: {diffs}")
            runs[mode]["field_differences"] = diffs
        rounds.append({"order": order, "runs": runs})
        write_json(out / f"case-{case.cells}-{case.viscosity:g}.json", {"config": asdict(case), "rounds": rounds})
        print("round", case.cells, len(rounds), {m: round(r["seconds"], 3) for m, r in runs.items()}, flush=True)
    print("finished", case.cells, case.viscosity, flush=True)


def retrain_large(prior, out):
    cases = [(n, nu) for n in (192, 320) for nu in (0.005, 0.05, 0.5)]
    tests = [(384, 0.05), (256, 0.025)]
    dt = 0.000075
    original = json.loads((prior / "labels.json").read_text())
    rule = json.loads((prior / "design.json").read_text())["rule"]
    if any(r["config"]["steps"] != 24 or not r["config"]["warm_start"] for r in original):
        raise ValueError("Expected the previous warm-started 24-step dataset")
    start = perf_counter()
    extra = collect(out, 24, cases=cases, dt=dt)
    model = train(original + extra, out)
    write_json(out / "retraining.json", {"original_groups": len(original), "added_cases": cases,
               "test_cases": tests, "dt": dt, "steps": 24, "original_rule": rule,
               "offline_seconds": perf_counter() - start})
    for n, nu in tests:
        case = Config(cells=n, viscosity=nu, steps=24, dt=dt, warm_start=True)
        compare(case, model, rule, np.random.default_rng(n), out,
                modes_to_test=("fixed", "rule", "previous_ann", "ann"),
                previous_model=prior / "velocity-selector.npz", blocks=1)


def confirm(source, out):
    design = json.loads((source / "design.json").read_text())
    selected = []
    for n, nu in design["test"]:
        original = json.loads((source / f"case-{n}-{nu:g}.json").read_text())
        rounds = original["rounds"]
        if len(rounds) != 8:
            raise ValueError("Confirmation requires all eight original paired rounds")
        fixed = np.array([r["runs"]["fixed"]["seconds"] for r in rounds])
        ann = np.array([r["runs"]["ann"]["seconds"] for r in rounds])
        if np.all(ann < fixed) and np.median(ann) <= 0.95 * np.median(fixed):
            selected.append(original["config"])
    write_json(out / "confirmation-design.json", {"cases": selected, "seed": 91})
    rng = np.random.default_rng(91)
    for settings in selected:
        compare(Config(**settings), source / "velocity-selector.npz", design["rule"], rng, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=(6, 24), default=24)
    parser.add_argument("--confirm-from", type=Path, help="Repeat all original clear wins with frozen weights")
    parser.add_argument("--large-from", type=Path, help="Benchmark the frozen 24-step policies on a 384 x 384 mesh")
    parser.add_argument("--retrain-large-from", type=Path, help="Extend the frozen training dataset on 192 and 320 cell meshes")
    args = parser.parse_args()
    out = new_directory(args.output)
    if args.retrain_large_from:
        retrain_large(args.retrain_large_from, out)
        parser.exit()
    if args.large_from:
        prior = args.large_from
        rule = json.loads((prior / "design.json").read_text())["rule"]
        case = Config(cells=384, viscosity=0.05, steps=24, dt=0.000075, warm_start=True)
        compare(case, prior / "velocity-selector.npz", rule, np.random.default_rng(384),
                out, modes_to_test=("fixed", "rule", "ann"))
        parser.exit()
    if args.confirm_from:
        confirm(args.confirm_from, out)
        parser.exit()
    start = perf_counter()
    records = collect(out, args.steps)
    model = train(records, out)
    rule = fit_rule(records)
    write_json(out / "design.json", {"steps": args.steps, "train": TRAIN, "test": TEST, "actions": [asdict(a) for a in ACTIONS],
               "rule": rule, "offline_seconds": perf_counter() - start, "clear_win": "8/8 paired wins and >=5% median time reduction"})
    rng = np.random.default_rng(34)
    for n, nu in TEST:
        compare(config(n, nu, args.steps), model, rule, rng, out)
