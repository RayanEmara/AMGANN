"""Training gate for threshold-only AMG on an unforced transient lid-driven cavity."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import fit_controls
from benchmark_selector import VelocitySelector, train
from benchmark_warm_policy import replay
from benchmark_warped_thresholds import fit_neighbors, neighbor_index
from ns_amg.fem import Config
from ns_amg.lid_cavity import simulate_cavity
from ns_amg.linear import SolverChoice
from ns_amg.pipeline import versions, write_json
from validate_lid_cavity import validate


THETAS = (.025, .1, .3, .5, .7, .9)
BASE = THETAS.index(.5)
ROLES = ("velocity", "pressure")
MODES = ("fixed", "constant", "stump", "neighbor", "ann")
SEED = 19872
REPEATS = 4


def make_cases(sizes, viscosities, ramps):
    return [{"cells": n, "viscosity": nu, "ramp": r}
            for n in sizes for nu in viscosities for r in ramps]


def study_design():
    return {"training": make_cases((18, 30, 42), (.01, .08), (.024, .072)),
            "reserved": make_cases((26, 46), (.025, .055), (.04, .06)),
            "physics": "Unforced unit square, initially quiescent, no slip on three walls; "
                       "tangential quartic lid 16x²(1−x)² rises to 1 with a C2 quintic ramp.",
            "dt": .003, "steps": 32, "rtol": 1e-9, "krylov_atol": 1e-13,
            "training_Re_peak_lid": [12.5, 100], "backend": "serial CPU PyAMG Ruge-Stuben",
            "seed": SEED, "thresholds": THETAS,
            "features": ["log2 cells", "log2 viscosity*dt*cells²", "log2 ramp/dt", "pressure indicator"],
            "models": ["warm fixed .5", "per-role constant", "per-role minimum-cost single split",
                       "per-role four inverse-squared-distance nearest settings", "8-unit tanh ANN"],
            "fit": "300 Adam updates, existing seeded smooth-L1 log-time regression, whole-mesh-size cross-validation",
            "label_repeats": REPEATS, "trajectory_budget": "one warmup plus four 6-way counterbalanced blocks per role; "
                          "one complete 5-way positional cycle for cross-validation, two for reserved if gate opens",
            "gate": "Optimistic casewise replay oracle >=10% geometric-mean full gain vs fixed AND "
                    "cross-fitted ANN >=10% faster than fixed AND >=5% vs each trained control, "
                    "with upper 95% bootstrap paired wall ratio <1 against each of four baselines.",
            "primary": "Geometric mean of per-case median paired wall ratios, including setup and policy loading",
            "time_limit": "09:35 Europe/Rome on 2026-11-28; never substitute partial folds for a result"}


def configuration(case):
    return Config(cells=case["cells"], viscosity=case["viscosity"], dt=.003, steps=32, warm_start=True)


def features(case, role):
    cfg = configuration(case)
    return np.array([np.log2(cfg.cells), np.log2(cfg.viscosity*cfg.dt*cfg.cells**2),
                     np.log2(case["ramp"]/cfg.dt), float(role == "pressure")], dtype=np.float32)


def label(case, rng):
    cfg = configuration(case)
    base, _, (matrices, rhs) = simulate_cavity(cfg, case["ramp"], capture=True)
    rows = []
    walls = []
    for role in ROLES:
        costs = [[] for _ in THETAS]
        failures = {}
        permutation = rng.permutation(len(THETAS))
        base_order = np.array([0, 1, 5, 2, 4, 3])
        orders = [rng.permutation(len(THETAS))]
        orders.extend(permutation[(base_order+j) % len(THETAS)]
                      for j in rng.permutation(len(THETAS))[:REPEATS])
        for rep, order in enumerate(orders):
            for index in order:
                j = int(index)
                if str(j) in failures:
                    continue
                try:
                    elapsed = replay(matrices[role], rhs[role], SolverChoice(theta=THETAS[j]),
                                     cfg.rtol, 2 if role == "velocity" else 1, backend="pyamg")
                except RuntimeError as exc:
                    if j == BASE or not str(exc).startswith("CG failed"):
                        raise
                    failures[str(j)] = str(exc)
                    continue
                if rep:
                    costs[j].append(elapsed)
        base_cost = np.median(costs[BASE])
        ratios = [float(np.median(c)/base_cost) if str(i) not in failures else 100.
                  for i, c in enumerate(costs)]
        rows.append({"case": case, "role": role, "split": "train",
                     "features": features(case, role).tolist(), "seconds": costs,
                     "cost_ratio": ratios, "failures": failures})
        walls.append(simulate_cavity(cfg, case["ramp"])[0]["seconds"])
    return {"case": case, "baseline_seconds": walls, "roles": rows, "linear": base["linear"],
            "validation": {key: max(abs(r[key]) for r in base["diagnostics"])
                           for key in ("weak_divergence", "relative_full_residual", "wall_error", "cfl")}}


def optimistic_headroom(records):
    ratios = []
    for rec in records:
        saved = 0.
        for row in rec["roles"]:
            medians = [np.median(s) if str(i) not in row["failures"] else np.inf
                       for i, s in enumerate(row["seconds"])]
            saved += medians[BASE]-min(medians)
        ratios.append(1.-saved/np.median(rec["baseline_seconds"]))
    if min(ratios) <= 0:
        raise ArithmeticError("Replayed savings exceeded baseline wall time")
    return {"case_time_ratios": ratios, "geomean_gain": float(1.-np.exp(np.mean(np.log(ratios))))}


def fit(rows, path):
    model = train(rows, path, "model.npz")
    controls = fit_controls(rows)
    neighbors = fit_neighbors(rows)
    # The per-role constants and one-split literals can be compiled into a small
    # policy; the nearest-neighbor table and ANN read their own frozen arrays.
    write_json(path/"simple.json", controls)
    np.savez(path/"neighbors.npz", **neighbors)
    return model, controls


def timed(case, mode, path, controls):
    start = perf_counter()
    predictor = VelocitySelector(path/"model.npz") if mode == "ann" else None
    if mode == "neighbor":
        with np.load(path/"neighbors.npz", allow_pickle=False) as data:
            table = {k: data[k] for k in data}
    def select(role):
        if mode == "constant":
            return THETAS[controls[role]["constant"]]
        x = features(case, role)
        if mode == "stump":
            col, cut, left, right = controls[role]["rule"]
            j = left if x[col] <= cut else right
        elif mode == "neighbor":
            j = neighbor_index(x, role, table)
        else:
            j = int(predictor.scores(x).argmin())
        return THETAS[j]
    report, fields, _ = simulate_cavity(configuration(case), case["ramp"], None if mode == "fixed" else select)
    return {"seconds": perf_counter()-start, "selected": report["selected"], "linear": report["linear"],
            "assembly_seconds": report["assembly_seconds"],
            "checks": {k: max(abs(d[k]) for d in report["diagnostics"])
                       for k in ("weak_divergence", "relative_full_residual", "wall_error", "cfl")}}, fields


def verify(arms, fields):
    base = fields["fixed"]
    for mode in MODES:
        for key, v in fields[mode].items():
            np.testing.assert_allclose(v, base[key], rtol=1e-7, atol=1e-7)
        if [arms[mode]["linear"][k]["solves"] for k in ROLES] != [64, 32]:
            raise AssertionError("Incomplete trajectory")
        ch = arms[mode]["checks"]
        if ch["weak_divergence"] > 1e-8 or ch["wall_error"] > 0 or ch["cfl"] > .5:
            raise AssertionError(ch)


def compare(case, path, controls, rounds, rng):
    pairs = []
    for cycle in range(rounds):
        names = np.asarray(rng.permutation(MODES))
        offsets = rng.permutation(len(MODES))
        shifts = np.array([0, 1, 4, 2, 3])
        if cycle % 2:
            shifts = shifts[::-1]
        for offset in offsets:
            order = names[(shifts + offset) % len(names)].tolist()
            arms, fields = {}, {}
            for m in order:
                arms[m], fields[m] = timed(case, m, path, controls)
            verify(arms, fields)
            pairs.append({"order": order, "arms": arms})
    return {"case": case, "paired_rounds": pairs}


def paired_summary(records):
    rng = np.random.default_rng(3861)
    summary = {}
    for mode in MODES:
        for comparator in [m for m in MODES if (m == "fixed" and mode != m) or (mode=="ann" and m != mode)]:
            ratios, draws = [], []
            for r in records:
                samples = np.asarray([t["arms"][mode]["seconds"]/t["arms"][comparator]["seconds"]
                                      for t in r["paired_rounds"]])
                ratios.append(float(np.median(samples)))
                draws.append(np.median(rng.choice(samples, (2000, len(samples))), axis=1))
            lookup = rng.integers(0, len(records), (len(records), 2000))
            boot = np.take_along_axis(np.stack(draws), lookup, axis=0)
            result = np.exp(np.mean(np.log(boot), axis=0))
            summary[f"{mode}/{comparator}"] = {"wall_ratio": float(np.exp(np.mean(np.log(ratios)))),
                "case_ratios": ratios, "bootstrap_95": np.quantile(result, [.025,.975]).tolist()}
    return summary


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    design = study_design()
    if args.stage == "design":
        write_json(out/"design.json", design)
        write_json(out/"physics-validation.json", validate())
        return
    if json.loads((out/"design.json").read_text()) != json.loads(json.dumps(design)):
        raise RuntimeError("Frozen design does not match")
    rng = np.random.default_rng(SEED)
    data = []
    for i, ix in enumerate(rng.permutation(len(design["training"]))):
        case = design["training"][int(ix)]
        path = out/f"label-{i:02d}.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            record = label(case, np.random.default_rng(SEED+100+i))
            write_json(path, record)
        if record["case"] != case:
            raise AssertionError("Stale label case")
        data.append(record)
        print(f"Labels {i+1}/{len(design['training'])}", case, flush=True)
    oracle = optimistic_headroom(data)
    write_json(out/"oracle.json", oracle)
    print("Oracle", oracle["geomean_gain"], flush=True)
    cv = []
    for size in sorted({r["case"]["cells"] for r in data}):
        work = out/f"fold-{size}"
        work.mkdir(exist_ok=True)
        _, controls = fit([row for rec in data if rec["case"]["cells"] != size for row in rec["roles"]], work)
        for i, r in enumerate(r for r in data if r["case"]["cells"] == size):
            path = work/f"case-{i}.json"
            if path.exists():
                paired = json.loads(path.read_text())
            else:
                paired = compare(r["case"], work, controls, 1, np.random.default_rng(SEED+54*size+i))
                write_json(path, paired)
            cv.append(paired)
            print("Completed held-size fold case", r["case"], flush=True)
    scores = paired_summary(cv)
    passed = oracle["geomean_gain"] >= .1 and all(scores[f"ann/{m}"]["wall_ratio"] <=
                (0.9 if m == "fixed" else .95) and scores[f"ann/{m}"]["bootstrap_95"][1] < 1.
                for m in MODES if m != "ann")
    write_json(out/"training-screen.json", {"scores": scores, "oracle": oracle, "passed": passed,
                                           "versions": versions("pyamg")})
    print("Gate", passed, {k: round(v["wall_ratio"],4) for k,v in scores.items()}, flush=True)
    if not passed:
        return
    work = out/"reserved"
    work.mkdir(exist_ok=True)
    _, controls = fit([row for rec in data for row in rec["roles"]], work)
    fresh = []
    for i, case in enumerate(design["reserved"]):
        paired = compare(case, work, controls, 2, np.random.default_rng(SEED+743+i))
        write_json(work/f"case-{i}.json", paired)
        fresh.append(paired)
    write_json(work/"scores.json", paired_summary(fresh))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("design", "screen"))
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
