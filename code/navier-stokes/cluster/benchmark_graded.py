"""AMG-strength selection on uniform and wall-refined Q2/Q1 meshes.

Train on backend-specific warm trajectory replays. Freeze all selectors before
timing end-to-end simulations on the predeclared held-out cell counts.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_selector import VelocitySelector, train
from benchmark_warm_policy import replay
from ns_amg.fem import Config, simulate
from ns_amg.linear import SolverChoice
from ns_amg.pipeline import new_directory, versions, write_json


THETAS = (0.025, 0.1, 0.3, 0.5, 0.7, 0.9)
BASE = THETAS.index(0.5)
GRADINGS = (0.0, 1.25, 2.0)
MODES = ("fixed", "constant", "rule", "ann")


def features(cfg, role):
    # Relative diffusion strength on the nominal cell and a geometry descriptor.
    return [np.log2(cfg.cells), np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
            cfg.wall_grading, float(role == "pressure")]


def settings(n, grading, viscosity, steps):
    # Same time grid for all three mesh geometries at a given resolution.
    return Config(cells=n, steps=steps, viscosity=viscosity, dt=0.005 / n,
                  wall_grading=grading, warm_start=True)


ROLES = ("velocity", "pressure")


def collect(cfg, backend, repetitions, rng, structured, *, actions=THETAS, feature_fn=features,
            needed_roles=ROLES):
    if not set(needed_roles).issubset(ROLES):
        raise ValueError("Unknown role requested for collection")
    if needed_roles:
        _, _, (matrices, sequences) = simulate(cfg, backend, capture=True, structured=structured)
    for role in ROLES:
        # Reserve the original permutations even when this role was checkpointed.
        # Runtime failures skip actions, never permutations.
        orders = [rng.permutation(len(actions)) for _ in range(repetitions + 1)]
        if role not in needed_roles:
            continue
        matrix = matrices[role]
        baseline_index = actions.index(0.5)
        samples = [[] for _ in actions]
        failures = {}
        for rep, order in enumerate(orders):
            for i in order:
                if i in failures:
                    continue
                try:
                    choice = actions[i]
                    if not isinstance(choice, SolverChoice):
                        choice = SolverChoice(theta=choice)
                    elapsed = replay(matrix, sequences[role], choice, cfg.rtol,
                                     components=2 if role == "velocity" else 1, backend=backend)
                except RuntimeError as exc:
                    if i == baseline_index or not str(exc).startswith("CG failed"):
                        raise
                    failures[int(i)] = str(exc)
                    continue
                if rep:
                    samples[i].append(elapsed)
        baseline = np.median(samples[baseline_index])
        costs = [np.median(s) / baseline if i not in failures else 100.
                 for i, s in enumerate(samples)]
        yield {"config": asdict(cfg), "role": role, "features": feature_fn(cfg, role), "split": "train",
               "seconds": samples, "failures": failures, "cost_ratio": costs}


def fit_controls(rows):
    controls = {}
    for role in ("velocity", "pressure"):
        role_rows = [r for r in rows if r["role"] == role]
        x = np.array([r["features"] for r in role_rows])
        costs = np.array([r["cost_ratio"] for r in role_rows])
        def best(subset):
            return int(costs[subset].mean(axis=0).argmin())
        idx = best(slice(None))
        loss = costs[:, idx].sum()
        rule = (0, 0., idx, idx)
        for column in range(x.shape[1]):
            vals = np.unique(x[:, column])
            for cut in (vals[1:] + vals[:-1]) / 2:
                left = x[:, column] <= cut
                lo, hi = best(left), best(~left)
                value = costs[left, lo].sum() + costs[~left, hi].sum()
                if value < loss:
                    loss, rule = value, (column, cut, lo, hi)
        controls[role] = {"constant": idx, "rule": rule}
    return controls


def timed(cfg, mode, model_path, controls, backend, structured, actions, feature_fn):
    start = perf_counter()
    model = VelocitySelector(model_path) if mode == "ann" else None
    def select(matrix, role, horizon):
        if mode == "constant":
            idx = controls[role]["constant"]
        elif mode == "rule":
            col, cut, lo, hi = controls[role]["rule"]
            idx = lo if feature_fn(cfg, role)[col] <= cut else hi
        else:
            idx = model.scores(np.asarray(feature_fn(cfg, role), dtype=np.float32)).argmin()
        return actions[idx]
    report, fields, _ = simulate(cfg, backend, select if mode != "fixed" else None, structured=structured)
    elapsed = perf_counter() - start
    return {"seconds": elapsed, "linear": report["linear"],
            "selection_seconds": report["selection_seconds"]}, fields


def compare(cfg, path, controls, backend, rng, out, blocks, structured, *,
            actions=THETAS, feature_fn=features):
    for mode in MODES:
        timed(cfg, mode, path, controls, backend, structured, actions, feature_fn)
    result = {"config": asdict(cfg), "rounds": []}
    for _ in range(blocks):
        modes = rng.permutation(MODES)
        for offset in rng.permutation(len(MODES)):
            # Balanced position and first-order carryover in each four-round block.
            order = [str(modes[(offset + j) % 4]) for j in (0, 1, 3, 2)]
            runs, fields = {}, {}
            for mode in order:
                runs[mode], fields[mode] = timed(cfg, mode, path, controls, backend, structured, actions, feature_fn)
            for mode in MODES:
                diffs = {name: float(np.max(np.abs(fields[mode][name] - fields["fixed"][name])))
                         for name in ("u", "v", "p")}
                if not np.isfinite(list(diffs.values())).all() or max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
                    raise RuntimeError(f"Field disagreement for {cfg}, {mode}: {diffs}")
                runs[mode]["field_differences"] = diffs
            result["rounds"].append({"order": order, "runs": runs})
            write_json(out / f"case-{cfg.cells}-grading{cfg.wall_grading:g}.json", result)
            print("round", cfg.cells, cfg.wall_grading, len(result["rounds"]),
                  {m: round(r["seconds"], 4) for m, r in runs.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("pilot", "cluster"), required=True)
    parser.add_argument("--structured", action="store_true", help="Use identical batched quadrature for every arm")
    parser.add_argument("--confirm", type=Path, help="Use an existing study's frozen selectors and evaluation design")
    args = parser.parse_args()
    out = new_directory(args.output)
    pilot = args.profile == "pilot"
    backend = "pyamg" if pilot else "petsc-cuda"
    sizes = (12, 24, 40) if pilot else (48, 96, 192)
    test_sizes = (18, 32) if pilot else (120, 176, 240)
    steps = 8 if pilot else 24
    blocks = 1 if pilot else 2
    tests = [asdict(settings(n, a, 0.05, steps)) for n in test_sizes for a in GRADINGS]
    rng = np.random.default_rng(94 if args.confirm else 41)
    start = perf_counter()
    if args.confirm:
        design = json.loads((args.confirm / "design.json").read_text())
        if (design["backend"] != backend or design["tests"] != tests or design["thetas"] != list(THETAS)
                or design.get("structured", False) != args.structured):
            raise ValueError("Frozen model and experiment design do not match")
        path = args.confirm / "model.npz"
        controls = design["controls"]
    else:
        rows = []
        write_json(out / "split.json", {"train_sizes": sizes, "eval": tests, "backend": backend})
        for n in sizes:
            for grading in GRADINGS:
                for nu in (0.01, 0.25):
                    cfg = settings(n, grading, nu, steps)
                    rows.extend(collect(cfg, backend, 2 if pilot else 3, rng, args.structured))
                    write_json(out / "labels.json", rows)
                    print("labelled", n, grading, nu, flush=True)
        path = train(rows, out, "model.npz")
        controls = fit_controls(rows)
    write_json(out / "design.json", {"tests": tests, "thetas": THETAS, "controls": controls,
               "backend": backend, "structured": args.structured, "versions": versions(backend), "blocks": blocks,
               "training_wall_seconds": perf_counter() - start, "confirmed_from": str(args.confirm) if args.confirm else None})
    for params in tests:
        compare(Config(**params), path, controls, backend, rng, out, blocks, args.structured)


if __name__ == "__main__":
    main()
