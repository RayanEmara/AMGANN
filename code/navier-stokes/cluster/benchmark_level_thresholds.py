"""Train and screen level-dependent 2-D Navier–Stokes AMG strength policies on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_graded import fit_controls
from benchmark_selector import VelocitySelector, train
from benchmark_warped_thresholds import cases, fit_neighbors, neighbor_index, save, simulate_case
from ns_amg.fem import Config, simulate
from ns_amg.level_strength import ACTIONS, COARSE, SCALARS, rs_hierarchy
from ns_amg.linear import AMGSolver
from ns_amg.pipeline import new_directory, versions
from ns_amg.warped_mesh import graph_features, warped_mesh


BASE = ACTIONS.index((.5, 0))
ROLES = ("velocity", "pressure")
MODES = ("fixed", "scalar_constant", "scalar_rule", "scalar_ann", "schedule_constant",
         "level_rule", "level_neighbor", "level_ann")
REPEATS = 4


def protocol():
    return {"train": cases((16, 28, 43, 60), (0., .35, .75), (.015, .3)),
            "test": cases((35, 57), (0., .56, .90), (.065,)),
            "actions": [list(a) for a in ACTIONS], "coarse_thresholds": list(COARSE.items()),
            "dynamic_rule": "At each coarse level, theta=.025 / .3 / .65 for nnz per row < 8 / < 14 / otherwise",
            "modes": MODES, "backend": "pyamg", "label_repeats": REPEATS, "paired_rounds": 8,
            "arch": "8 tanh full-cost outputs at finest; conditional 8 tanh continuation-cost model at level one",
            "criteria": "Training 95th bootstrap percentiles >=10% gain vs fixed .5 and >=2% each vs case-optimal scalar and best per-role fixed schedule",
            "seed": 481}


def coarse_features(coarse, a, fine, cfg, role, horizon, geometry):
    return np.r_[graph_features(coarse, cfg, role, horizon, geometry), fine,
                 coarse.shape[0]/a.shape[0], coarse.nnz/a.nnz].astype(np.float32)


def replay(a, seq, cfg, role, action):
    start = perf_counter()
    fine, code = action
    h, _, _ = rs_hierarchy(a, fine, code)
    solver = AMGSolver(a, fine, "pyamg", cfg.rtol, preconditioning_matrix=h.aspreconditioner(cycle="V"))
    history = [[] for _ in range(2 if role == "velocity" else 1)]
    try:
        for i, rhs in enumerate(seq):
            states = history[i % len(history)]
            guess = None if not states else states[-1]
            if len(states) == 2:
                guess = 2 * guess - states[0]
            states.append(solver.solve(rhs, initial_guess=guess))
            if len(states) > 2:
                states.pop(0)
    finally:
        solver.close()
    return perf_counter() - start, h


def collect(case, rng):
    cfg = Config(**case["config"])
    base, _, (matrices, seqs) = simulate_case(case, capture=True)
    wall = [simulate_case(case)[0]["seconds"]]
    roles = []
    for role in ROLES:
        a, seq = matrices[role], seqs[role]
        fine_x = graph_features(a, cfg, role, len(seq), base["geometry"])
        next_x = {}
        seconds = [[] for _ in ACTIONS]
        failed = {}
        order = rng.permutation(len(ACTIONS))
        orders = [rng.permutation(len(ACTIONS))]
        orders.extend(np.roll(order, offset) for offset in rng.permutation([0, 3, 7, 10]))
        for rep, items in enumerate(orders):
            for idx in items:
                i = int(idx)
                fine, code = ACTIONS[i]
                if i in failed:
                    continue
                try:
                    elapsed, hierarchy = replay(a, seq, cfg, role, (fine, code))
                except RuntimeError as exc:
                    if i == BASE or not str(exc).startswith("CG failed"):
                        raise
                    failed[i] = str(exc)
                    continue
                if rep > 0:
                    seconds[i].append(elapsed)
                if fine in COARSE and str(fine) not in next_x and len(hierarchy.levels) > 1:
                    x = coarse_features(hierarchy.levels[1].A, a, fine, cfg, role, len(seq), base["geometry"])
                    next_x[str(fine)] = x.tolist()
        med = [np.median(times) if j not in failed else None for j, times in enumerate(seconds)]
        roles.append({**case, "role": role, "split": "train", "features": fine_x.tolist(),
                      "coarse_features": next_x, "seconds": seconds, "failures": failed,
                      "cost_ratio": [float(v/med[BASE]) if v is not None else 100. for v in med]})
        wall.append(simulate_case(case)[0]["seconds"])
    return {"case": case, "roles": roles, "baseline_seconds": wall, "loadavg_after": os.getloadavg()}


def training_stages(records):
    full = [r for item in records for r in item["roles"]]
    scalar = [{**r, "cost_ratio": r["cost_ratio"][:len(SCALARS)]} for r in full]
    conditional = []
    for row in full:
        for fstr, x in row["coarse_features"].items():
            fine = float(fstr)
            costs = np.array([row["cost_ratio"][ACTIONS.index((fine, code))] for code in range(3)])
            conditional.append({**row, "features": x, "cost_ratio": (costs/costs[0]).tolist()})
    return {"full": full, "scalar": scalar, "coarse": conditional}


def screen(records, constants):
    rng = np.random.default_rng(827)
    reps = 2000
    all_points, all_boot = [], []
    for r in records:
        wall = np.array(r["baseline_seconds"])
        vectors = np.full((4, reps + 1), np.median(wall))
        vectors[:, 1:] = np.median(rng.choice(wall, (reps, len(wall))), axis=1)
        for row in r["roles"]:
            costs = np.asarray([s if j not in {int(k) for k in row["failures"]} else [np.inf]*REPEATS
                                for j,s in enumerate(row["seconds"])])
            boot = np.median(costs[:, rng.integers(0, REPEATS, (reps, REPEATS))], axis=-1)
            values = np.column_stack((np.median(costs, axis=1), boot))
            vectors[1] += values[:len(SCALARS)].min(0) - values[BASE]
            vectors[2] += values[constants[row["role"]]] - values[BASE]
            vectors[3] += values.min(0) - values[BASE]
        if np.min(vectors) <= 0:
            raise ValueError("Replay costs incompatible with end-to-end estimates")
        ratios = vectors[3] / vectors[:3]
        all_points.append(ratios[:, 0])
        all_boot.append(ratios[:, 1:])
    points = 1 - np.exp(np.log(all_points).mean(0))
    indices = rng.integers(0, len(records), (len(records), 1, reps))
    boot = 1 - np.exp(np.log(np.take_along_axis(np.asarray(all_boot), indices, axis=0)).mean(0))
    bounds = np.quantile(boot, (.05,.95), axis=1)
    report = {k: {"gain": float(points[i]), "bootstrap_5_95": bounds[:, i].tolist()}
              for i, k in enumerate(("vs_fixed", "vs_per_case_best_scalar", "vs_constant_schedule"))}
    report["continue"] = bool(np.all(bounds[1] >= [.10, .02, .02]))
    return report


class Decisions:
    def __init__(self, mode, directory, controls):
        self.mode, self.controls, self.models = mode, controls, {}
        stages = (["scalar"] if mode == "scalar_ann" else ["full", "coarse"])
        if mode.endswith("_ann"):
            self.models = {stage: VelocitySelector(directory / (stage + ".npz")) for stage in stages}
        elif mode == "level_neighbor":
            for stage in stages:
                with np.load(directory / (stage + "-neighbor.npz"), allow_pickle=False) as weights:
                    self.models[stage] = dict(weights)

    def index(self, stage, role, x):
        if self.mode.endswith("_constant"):
            return self.controls[stage][role]["constant"]
        if self.mode.endswith("_rule"):
            col, cut, lo, hi = self.controls[stage][role]["rule"]
            return lo if x[col] <= cut else hi
        if self.mode == "level_neighbor":
            return neighbor_index(x, role, self.models[stage])
        return int(self.models[stage].scores(x).argmin())


def timed(case, mode, out, controls):
    cfg = Config(**case["config"])
    start = perf_counter()
    mesh, geometry = warped_mesh(cfg.cells, case["strength"])
    policy = Decisions(mode, out, controls) if mode != "fixed" else None
    decisions = {}

    def pick(stage, role, a, horizon):
        x = None if mode.endswith("_constant") else graph_features(a, cfg, role, horizon, geometry)
        return policy.index(stage, role, x)

    def scalar(a, role, horizon):
        fine = SCALARS[pick("scalar", role, a, horizon)]
        decisions[role] = {"finest": fine, "continuation": 0}
        return fine

    def hierarchy(d, role, a):
        horizon = 2*cfg.steps if role == "velocity" else cfg.steps+1
        fine, code = ACTIONS[pick("full", role, a, horizon)]
        def choose_coarse(current, theta):
            x = coarse_features(current, a, theta, cfg, role, horizon, geometry)
            return policy.index("coarse", role, x)
        h, thresholds, actual = rs_hierarchy(a, fine, code,
            choose_coarse=None if mode == "schedule_constant" else choose_coarse)
        decisions[role] = {"finest": fine, "continuation": actual, "levels": thresholds}
        return h.aspreconditioner(cycle="V")

    selector = scalar if mode.startswith("scalar_") else None
    factory = hierarchy if mode.startswith(("level_", "schedule_")) else None
    report, fields, _ = simulate(cfg, "pyamg", selector, preconditioner_factory=factory, mesh=mesh)
    cfl = np.sqrt(2)*max(d["cfl"] for d in report["diagnostics"]) / geometry["minimum_singular_bound"]
    if cfl > .5 or max(d["weak_divergence"] for d in report["diagnostics"]) > 1e-8:
        raise ValueError("Warped case failed physical validation")
    return {"seconds": perf_counter()-start, "decisions": decisions, "linear": report["linear"],
            "selection_seconds": report["selection_seconds"], "cfl_bound": cfl}, fields


def evaluate(out, design, controls):
    rng = np.random.default_rng(846)
    cases_out = []
    for case in design["test"]:
        dest = out / f"test-{case['config']['cells']}-warp{case['strength']}.json"
        if dest.exists():
            raise FileExistsError(dest)
        for m in MODES:
            timed(case, m, out, controls)
        rows = []
        names = rng.permutation(MODES)
        for shift in rng.permutation(len(names)):
            order = names[(np.array([0,1,7,2,6,3,5,4])+shift) % len(names)]
            values, fields = {}, {}
            for mode in order:
                values[mode], fields[mode] = timed(case, mode, out, controls)
            for m in MODES:
                errors = [float(np.max(np.abs(fields[m][k] - fields["fixed"][k]))) for k in ("u","v","p")]
                if not np.isfinite(errors).all() or max(errors[:2]) > 1e-6 or errors[2] > 1e-5:
                    raise ValueError(f"{m} fields failed accuracy check: {errors}")
                values[m]["field_differences"] = errors
            rows.append({"order": order.tolist(), "runs": values})
            save(dest, {"case": case, "rounds": rows})
        median = {m: float(np.median([r["runs"][m]["seconds"] for r in rows])) for m in MODES}
        cases_out.append({"case":case, "medians":median})
        print(dest.name, median, flush=True)
    save(out / "held-out-summary.json", {"cases": cases_out, "reduction_vs_fixed": {
        m: float(1 - np.exp(np.mean(np.log([c["medians"][m]/c["medians"]["fixed"] for c in cases_out]))))
        for m in MODES}})


def main(args):
    design = protocol()
    if args.evaluate:
        out = args.output
        if json.loads((out / "design.json").read_text())["protocol"] != json.loads(json.dumps(design)):
            raise ValueError("Protocol changed since training")
        if not json.loads((out / "headroom.json").read_text())["continue"]:
            raise ValueError("Insufficient training headroom for new level policies")
        for name, sha in json.loads((out / "frozen.json").read_text()).items():
            if hashlib.sha256((out / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Frozen artifact changed: {name}")
        evaluate(out, design, json.loads((out / "controls.json").read_text()))
        return
    out = new_directory(args.output)
    save(out / "design.json", {"protocol": design, "versions": versions("pyamg"), "loadavg_before": os.getloadavg()})
    rng, records = np.random.default_rng(design["seed"]), []
    for i in rng.permutation(len(design["train"])):
        records.append(collect(design["train"][i], rng))
        save(out / "labels.json", records)
        print("labelled", len(records), "/", len(design["train"]), flush=True)
    datasets = training_stages(records)
    controls = {stage: fit_controls(rows) for stage, rows in datasets.items()}
    save(out / "controls.json", controls)
    headroom = screen(records, {r: controls["full"][r]["constant"] for r in ROLES})
    save(out / "headroom.json", headroom)
    print(json.dumps(headroom, indent=2), flush=True)
    if headroom["continue"]:
        files = ["controls.json"]
        for stage, rows in datasets.items():
            name = stage + ".npz"
            train(rows, out, name)
            files.append(name)
            if stage != "scalar":
                name = stage + "-neighbor.npz"
                np.savez(out / name, **fit_neighbors(rows))
                files.append(name)
        save(out / "frozen.json", {f: hashlib.sha256((out/f).read_bytes()).hexdigest() for f in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--evaluate", action="store_true")
    main(p.parse_args())
