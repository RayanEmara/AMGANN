"""Threshold-only AMG study on fixed-boundary, nonseparable quadrilateral meshes."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_graded import fit_controls
from benchmark_selector import VelocitySelector, train
from benchmark_warm_policy import replay
from ns_amg.fem import Config, simulate
from ns_amg.linear import SolverChoice
from ns_amg.pipeline import new_directory, versions, write_json
from ns_amg.warped_mesh import graph_features, warped_mesh


THRESHOLDS = (0.025, 0.1, 0.3, 0.5, 0.7, 0.9)
BASE = THRESHOLDS.index(0.5)
ROLES = ("velocity", "pressure")
MODES = ("fixed", "constant", "stump", "neighbor", "ann")
LABEL_REPEATS = 6
SEED = 713


def cases(sizes, strengths, viscosities):
    return [{"config": asdict(Config(cells=n, steps=24, dt=.0025/n, viscosity=nu, warm_start=True)),
             "strength": a} for n in sizes for a in strengths for nu in viscosities]


def study_design():
    return {"train": cases((18, 30, 45, 66), (.15, .50, .85), (.01, .12, .65)),
            "test": cases((37, 58), (.32, .70), (.035, .23)), "thresholds": THRESHOLDS,
            "backend": "pyamg", "quadrature": "reference Q2/Q1 with order 6", "label_repeats": LABEL_REPEATS,
            "evaluation_rounds": 10, "seed": SEED, "modes": MODES,
            "ann": "One 8-unit tanh hidden layer; Adam 300 steps smooth-L1 loss on log cost ratios; seed 7",
            "controls": "Per-role constant and one-split cost rule; per-role four inverse-distance nearest neighbors with train-only feature scales",
            "headroom_screen": "Continue if 95% bootstrap upper end of case-weighted training best-action end-to-end time reduction reaches 10%",
            "primary": "Equal-case geometric mean of median full-simulation time ratios, all test cases",
            "map": "s/(3*pi) times (sin(pi*x)^2 sin(2*pi*y), -sin(pi*y)^2 sin(2*pi*x))"}


def simulate_case(case, make_selector=None, capture=False, *, backend="pyamg"):
    cfg = Config(**case["config"])
    start = perf_counter()
    mesh, geometry = warped_mesh(cfg.cells, case["strength"])
    select = make_selector(cfg, geometry) if make_selector else None
    report, fields, snapshots = simulate(cfg, backend, select, capture, mesh=mesh)
    if backend == "petsc-cuda":
        for role, op in report["linear"].items():
            if (op["matrix_type"] != "seqaijcusparse" or op["vector_type"] != "seqcuda"
                    or op["preconditioner"] != "hypre" or op["theta"] not in THRESHOLDS):
                raise RuntimeError(f"Unexpected CUDA matrix, vector or AMG policy for {role}")
    # On each bilinear element ||J^-1||_2 <= 1/sigma_min. The sqrt(2)
    # converts the transformed velocity's 2-norm to the CFL's 1-norm.
    cfl = np.sqrt(2) * max(d["cfl"] for d in report["diagnostics"]) / geometry["minimum_singular_bound"]
    if cfl > .5:
        raise RuntimeError(f"Conservative warped-grid CFL bound exceeded: {cfl}")
    if max(d["weak_divergence"] for d in report["diagnostics"]) > 1e-8:
        raise RuntimeError("Velocity projection failed on the warped mesh")
    return {"seconds": perf_counter() - start, "geometry": geometry, "cfl_bound": cfl,
            "linear": report["linear"], "selection_seconds": report["selection_seconds"],
            "final_diagnostics": report["diagnostics"][-1]}, fields, snapshots


def collect(case, rng, *, backend="pyamg", repeats=LABEL_REPEATS):
    if not 1 <= repeats <= len(THRESHOLDS):
        raise ValueError("Expected one to six timed threshold blocks")
    base, _, (matrices, sequences) = simulate_case(case, capture=True, backend=backend)
    cfg = Config(**case["config"])
    wall = [simulate_case(case, backend=backend)[0]["seconds"]]
    result = []
    for role in ROLES:
        matrix = matrices[role]
        horizon = len(sequences[role])
        x = graph_features(matrix, cfg, role, horizon, base["geometry"])
        samples = [[] for _ in THRESHOLDS]
        failed = {}
        shuffled = rng.permutation(len(THRESHOLDS))
        # Six-action Williams schedule balances position and first-order carryover.
        orders = [rng.permutation(len(THRESHOLDS))]
        orders.extend(shuffled[(np.array([0, 1, 5, 2, 4, 3]) + j) % len(THRESHOLDS)]
                      for j in rng.permutation(len(THRESHOLDS))[:repeats])
        for i, order in enumerate(orders):
            for col in order:
                j = int(col)
                if j in failed:
                    continue
                try:
                    elapsed = replay(matrix, sequences[role], SolverChoice(theta=THRESHOLDS[j]),
                                     cfg.rtol, 2 if role == "velocity" else 1, backend=backend)
                except RuntimeError as exc:
                    if j == BASE or not str(exc).startswith("CG failed"):
                        raise
                    failed[j] = str(exc)
                    continue
                if i:
                    samples[j].append(elapsed)
        med = [float(np.median(s)) if j not in failed else None for j, s in enumerate(samples)]
        ratios = [cost / med[BASE] if cost is not None else 100.0 for cost in med]
        result.append({**case, "split": "train", "role": role, "features": x.tolist(),
                       "seconds": samples, "failures": failed, "cost_ratio": ratios})
        wall.append(simulate_case(case, backend=backend)[0]["seconds"])
    return {"case": case, "baseline_seconds": wall, "geometry": base["geometry"],
            "cfl_bound": base["cfl_bound"], "roles": result, "capture_linear": base["linear"]}


def headroom(reports):
    """Replays estimate avoidable setup+solve time relative to the full baseline.

    Resample complete repeat blocks (jointly across thresholds within each role)
    and training cases. Taking a minimum on the same labels favors the oracle.
    This is an optimistic training estimate, not an end-to-end speed result.
    """
    rng = np.random.default_rng(892)
    replicates = 2000
    point, boot, scatter = [], [], []
    for r in reports:
        advantage = 0.0
        resampled_advantage = np.zeros(replicates)
        for row in r["roles"]:
            times = np.array([s if j not in {int(k) for k in row["failures"]} else [np.inf]*LABEL_REPEATS
                              for j, s in enumerate(row["seconds"])])
            med = np.median(times, axis=1)
            advantage += med[BASE] - med.min()
            scatter.append(float(np.median(np.abs(times[BASE] - med[BASE])) / med[BASE]))
            select = rng.integers(0, LABEL_REPEATS, (replicates, LABEL_REPEATS))
            block = np.median(times[:, select], axis=-1)
            resampled_advantage += block[BASE] - block.min(0)
        wall = np.array(r["baseline_seconds"])
        point.append(1 - advantage / np.median(wall))
        draw = rng.choice(wall, (replicates, len(wall)))
        boot.append(1 - resampled_advantage / np.median(draw, axis=1))
    if min(point) <= 0 or np.min(boot) <= 0:
        raise RuntimeError("Replay savings exceeded measured full-case duration; investigate timing stability")
    indices = rng.integers(0, len(boot), (len(boot), replicates))
    ratios = np.take_along_axis(np.array(boot), indices, axis=0)
    gain = 1 - np.exp(np.log(ratios).mean(axis=0))
    upper = float(np.quantile(gain, .95))
    return {"best_action_training_gain": float(1 - np.exp(np.log(point).mean())),
            "bootstrap_5_95": [float(np.quantile(gain, .05)), upper],
            "median_fixed_replay_mad_over_median": float(np.median(scatter)),
            "run_held_out": upper >= .10,
            "per_case_estimated_ratios": point}


def fit_neighbors(rows):
    arrays = {}
    for role in ROLES:
        fit_rows = [r for r in rows if r["role"] == role]
        x = np.array([r["features"] for r in fit_rows])
        y = np.array([r["cost_ratio"] for r in fit_rows])
        scale = np.maximum(x.std(axis=0), 1e-4)
        arrays.update({role + "_x": x, role + "_y": y, role + "_scale": scale})
    return arrays


def neighbor_index(x, role, weights):
    d2 = np.sum(((x - weights[role + "_x"]) / weights[role + "_scale"])**2, axis=1)
    idx = np.argsort(d2, kind="stable")[:4]
    w = 1 / np.maximum(d2[idx], 1e-8)
    return int((w @ weights[role + "_y"][idx]).argmin())


def training_mesh_validation(reports, *, hidden=8, seed=7):
    """Leave out every row for one training mesh size at a time."""
    held = []
    sizes = sorted({r["case"]["config"]["cells"] for r in reports})
    with TemporaryDirectory() as work:
        for size in sizes:
            fit_rows = [x for r in reports if r["case"]["config"]["cells"] != size for x in r["roles"]]
            controls, neighbors = fit_controls(fit_rows), fit_neighbors(fit_rows)
            network = VelocitySelector(train(fit_rows, Path(work), "model.npz", hidden=hidden, seed=seed))
            for record in reports:
                case = record["case"]
                if case["config"]["cells"] != size:
                    continue
                deltas = dict.fromkeys(MODES, 0.)
                choices = {}
                for row in record["roles"]:
                    role, x = row["role"], np.asarray(row["features"], dtype=np.float32)
                    col, cut, left, right = controls[role]["rule"]
                    picks = {"fixed": BASE, "constant": controls[role]["constant"],
                             "stump": left if x[col] <= cut else right,
                             "neighbor": neighbor_index(x, role, neighbors),
                             "ann": int(network.scores(x).argmin())}
                    choices[role] = {m: THRESHOLDS[j] for m, j in picks.items()}
                    for mode, j in picks.items():
                        if str(j) in row["failures"]:
                            deltas[mode] = None
                        elif deltas[mode] is not None:
                            deltas[mode] += np.median(row["seconds"][j]) - np.median(row["seconds"][BASE])
                wall = np.median(record["baseline_seconds"])
                ratios = {m: None if v is None else float(1 + v/wall) for m, v in deltas.items()}
                held.append({"case": case, "thresholds": choices, "estimated_full_time_ratios": ratios})
    aggregate = {}
    for m in MODES:
        vals = [r["estimated_full_time_ratios"][m] for r in held]
        n_failed = vals.count(None)
        wins = sum(v < 1 for v in vals if v is not None)
        aggregate[m] = {"failures": n_failed, "wins": wins,
                        "case_weighted_estimated_gain": None if n_failed else float(1-np.exp(np.mean(np.log(vals))))}
    return {"aggregate": aggregate, "predictions": held}


def policy(mode, out, controls):
    def build(cfg, geometry):
        network = VelocitySelector(out / "model.npz") if mode == "ann" else None
        if mode == "neighbor":
            with np.load(out / "neighbors.npz", allow_pickle=False) as data:
                nearest = dict(data)
        def select(matrix, role, horizon):
            if mode == "constant":
                j = controls[role]["constant"]
            else:
                if mode == "stump":
                    col, cut, left, right = controls[role]["rule"]
                    # A one-feature rule can use known geometry/context scalars
                    # without scanning any matrix entries.
                    context = {0: np.log2(matrix.shape[0]), 1: np.log2(cfg.viscosity * cfg.dt * cfg.cells**2),
                               2: np.log2(horizon), 3: float(role == "pressure"),
                               8: geometry["p90_condition_bound"], 9: geometry["minimum_singular_bound"]}
                    value = context[col] if col in context else graph_features(matrix, cfg, role, horizon, geometry)[col]
                    j = left if value <= cut else right
                else:
                    x = graph_features(matrix, cfg, role, horizon, geometry)
                    j = neighbor_index(x, role, nearest) if mode == "neighbor" else int(network.scores(x).argmin())
            return THRESHOLDS[j]
        return select
    return None if mode == "fixed" else build


def save(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def main(args):
    design = study_design()
    if args.validate_training:
        out = args.output
        records = json.loads((out / "labels.json").read_text())
        saved = json.loads((out / "design.json").read_text())["protocol"]
        if saved != json.loads(json.dumps(design)) or len(records) != len(design["train"]):
            raise ValueError("Incomplete training labels or a changed study design")
        validation = training_mesh_validation(records)
        save(out / "training-cv.json", validation)
        print(json.dumps(validation["aggregate"], indent=2))
        return
    if args.evaluate:
        out = args.output
        stored = json.loads((out / "design.json").read_text())
        if stored["protocol"] != json.loads(json.dumps(design)):
            raise ValueError("Frozen evaluation protocol differs from original")
        screen = json.loads((out / "headroom.json").read_text())
        if not screen["run_held_out"]:
            raise ValueError("Predeclared training-only screen did not reach the evaluation criterion")
        controls = json.loads((out / "controls.json").read_text())
        frozen = json.loads((out / "frozen.json").read_text())
        for name, digest in frozen.items():
            if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen artifact changed: {name}")
        evaluate(out, controls, design)
        return
    out = new_directory(args.output)
    save(out / "design.json", {"protocol": design, "versions": versions("pyamg"), "cpu_count": os.cpu_count(),
                               "loadavg_before": os.getloadavg()})
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(design["train"]))
    reports = []
    for index in order:
        case = design["train"][index]
        report = collect(case, rng)
        report["loadavg_after"] = os.getloadavg()
        reports.append(report)
        save(out / "labels.json", reports)
        print("training case", len(reports), "/", len(order), case["config"]["cells"], case["strength"],
              case["config"]["viscosity"], flush=True)
    screen = headroom(reports)
    save(out / "headroom.json", screen)
    rows = [role for report in reports for role in report["roles"]]
    train(rows, out, "model.npz")
    save(out / "controls.json", fit_controls(rows))
    np.savez(out / "neighbors.npz", **fit_neighbors(rows))
    save(out / "frozen.json", {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                               for name in ("model.npz", "controls.json", "neighbors.npz")})
    print(json.dumps({k: v for k, v in screen.items() if k != "per_case_estimated_ratios"}))


def balanced_orders(rng):
    perm = rng.permutation(MODES)
    pattern = np.array([0, 1, 4, 2, 3])
    orders = []
    for forward in (True, False):
        for offset in rng.permutation(len(MODES)):
            seq = perm[(pattern + offset) % len(MODES)]
            orders.append((seq if forward else seq[::-1]).tolist())
    return orders


def paired_round(case, order, out, controls, backend, *, report_cg_failures=False):
    runs, fields = {}, {}
    for mode in order:
        try:
            runs[mode], fields[mode], _ = simulate_case(case, policy(mode, out, controls), backend=backend)
        except RuntimeError as exc:
            if not report_cg_failures or mode == "fixed" or not str(exc).startswith("CG failed"):
                raise
            runs[mode] = {"failure": str(exc)}
    for m in fields:
        diffs = {f: float(np.max(np.abs(fields[m][f] - fields["fixed"][f]))) for f in ("u", "v", "p")}
        if not np.isfinite(list(diffs.values())).all() or max(diffs["u"], diffs["v"]) > 1e-6 or diffs["p"] > 1e-5:
            if not report_cg_failures:
                raise RuntimeError(f"Field disagreement for {case}, {m}: {diffs}")
            runs[m]["failure"] = "Field disagreement"
        runs[m]["field_differences"] = diffs
    return {"order": order, "runs": runs}


def evaluate(out, controls, design):
    rng = np.random.default_rng(1061)
    summaries = []
    for case in design["test"]:
        cfg = case["config"]
        target = out / f"case-{cfg['cells']}-warp{case['strength']}-nu{cfg['viscosity']}.json"
        if target.exists():
            raise FileExistsError(f"Evaluation already present: {target}")
        for m in MODES:
            simulate_case(case, policy(m, out, controls))
        rows = []
        for order in balanced_orders(rng):
            rows.append(paired_round(case, order, out, controls, "pyamg"))
            save(target, {"case": case, "rounds": rows})
        times = {m: np.array([r["runs"][m]["seconds"] for r in rows]) for m in MODES}
        med = {m: float(np.median(t)) for m, t in times.items()}
        summaries.append({"case": case, "medians": med,
                          "ann_pair_wins": {m: int(np.sum(times["ann"] < times[m])) for m in MODES if m != "ann"},
                          "ann_decisions": {role: rows[0]["runs"]["ann"]["linear"][role]["theta"] for role in ROLES}})
        print("measured", target.name, med, flush=True)
    gains = {}
    for m in MODES:
        ratios = [s["medians"][m] / s["medians"]["fixed"] for s in summaries]
        gains[m] = float(1 - np.exp(np.mean(np.log(ratios))))
    save(out / "held-out-summary.json", {"case_weighted_reduction_vs_fixed": gains, "cases": summaries})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--validate-training", action="store_true", help="Predict every training size in mesh-group validation")
    stage.add_argument("--evaluate", action="store_true", help="Time frozen policies if the training-only screen passed")
    main(p.parse_args())
