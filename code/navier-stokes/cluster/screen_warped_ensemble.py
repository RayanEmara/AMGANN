"""Estimate threshold-selection opportunity from repeated GPU training timings only."""
import argparse
from pathlib import Path

import numpy as np

from benchmark_graded import fit_controls
from benchmark_selector import VelocitySelector, train
from benchmark_warped_gpu import check_record, digest, protocol, read_checkpoint
from benchmark_warped_thresholds import BASE, THRESHOLDS, fit_neighbors, neighbor_index, save
from ns_amg.pipeline import new_directory


MEMBERS = 16
DESIGN = {
    "source": "Only the 24 original warped CUDA training cases and their three timed repeat blocks.",
    "validation": "Exclude each entire mesh size, including both roles, all warps and all viscosities.",
    "ensemble": "16 bootstrap samples stratified by remaining mesh size. Keep each physical case's velocity and pressure rows together. Draw one measured block for each role and use that block for all six actions.",
    "ann": "Original eight-hidden-unit MLP fitted independently to each sample. Compare each action with the training-only best constant for its role. Minimize the upper quartile of the member cost differences. Ties retain the constant.",
    "controls": "Fixed .5, per-role constant, one-split rule, four-neighbor, original single ANN, and bagged linear ridge with the same inputs, samples and upper-quartile decision.",
    "diagnostic": "A per-case calibration selects each role's best setting on two repeats and scores on the third. Rotate through all three repeats. The in-sample minimum additionally shows best apparent opportunity. Neither is a deployable selector.",
    "score": "Add measured replay time differences for both roles to the median measured complete warm .5 wall time. No inference/setup overhead for the selectors is charged in this optimistic training screen.",
    "gate": "For an additional GPU benchmark require projected geometric time reduction of at least 10% against warm .5 and a positive paired bootstrap lower 5th percentile against all prespecified conventional controls.",
}


def samples(records, rng):
    rows = []
    for size in sorted({r["case"]["config"]["cells"] for r in records}):
        group = [r for r in records if r["case"]["config"]["cells"] == size]
        for index in rng.integers(len(group), size=len(group)):
            for role in group[index]["roles"]:
                block = np.asarray(role["seconds"])[:, rng.integers(3)]
                rows.append({**role, "cost_ratio": (block / block[BASE]).tolist()})
    return rows


def linear_predictions(rows, x):
    features = np.array([r["features"] for r in rows])
    mean, scale = features.mean(axis=0), features.std(axis=0).clip(1e-5)
    features = (features-mean)/scale
    targets = np.log([r["cost_ratio"] for r in rows])
    offset = targets.mean(axis=0)
    weights = np.linalg.solve(features.T @ features + np.eye(features.shape[1]), features.T @ (targets-offset))
    return (x-mean)/scale @ weights + offset


def fit_fold(records, out, size):
    fitting = [r for r in records if r["case"]["config"]["cells"] != size]
    held = [r for r in records if r["case"]["config"]["cells"] == size]
    rows = [row for case in fitting for row in case["roles"]]
    test = [row for case in held for row in case["roles"]]
    x = np.asarray([r["features"] for r in test], dtype=np.float32)
    controls, neighbors = fit_controls(rows), fit_neighbors(rows)
    single = VelocitySelector(train(rows, out, "single.npz")).scores(x)
    ann, ridge = [], []
    rng = np.random.default_rng([19271, size])
    for i in range(MEMBERS):
        draw = samples(fitting, rng)
        ann.append(VelocitySelector(train(draw, out, f"member-{i}.npz")).scores(x))
        ridge.append(linear_predictions(draw, x))
    results = []
    for i, case in enumerate(held):
        wall = float(np.median(case["baseline_seconds"]))
        deltas, choices = {}, {}
        for j, row in enumerate(case["roles"]):
            k, role = 2*i+j, row["role"]
            times = np.asarray(row["seconds"])
            med = np.median(times, axis=1)
            constant = controls[role]["constant"]
            column, cut, left, right = controls[role]["rule"]
            picks = {"fixed": BASE, "constant": constant, "rule": left if x[k,column] <= cut else right,
                     "neighbor": neighbor_index(x[k], role, neighbors), "single_ann": int(single[k].argmin()),
                     "in_sample_best": int(med.argmin())}
            for name, predictions in (("ensemble_ann", ann), ("ensemble_ridge", ridge)):
                scores = np.asarray(predictions)[:, k]
                upper = np.quantile(scores-scores[:, [constant]], .75, axis=0)
                picks[name] = int(upper.argmin()) if upper.min() < 0 else constant
            choices[role] = {name:THRESHOLDS[pick] for name,pick in picks.items()}
            for name,pick in picks.items():
                deltas[name] = deltas.get(name, 0.) + med[pick]-med[BASE]
            calibration = []
            for b in range(3):
                pick = np.median(np.delete(times,b,axis=1),axis=1).argmin()
                calibration.append(times[pick,b]-times[BASE,b])
            deltas["two_repeat_calibration"] = deltas.get("two_repeat_calibration", 0.) + np.mean(calibration)
        ratios = {name:float(1+dt/wall) for name,dt in deltas.items()}
        if not all(np.isfinite(v) and v > 0 for v in ratios.values()):
            raise ValueError("Invalid time estimate")
        results.append({"case":case["case"], "decisions":choices, "estimated_ratios":ratios})
    return results


def run(source, output):
    design = protocol("cluster")
    records = []
    for i, case in enumerate(design["train"]):
        expected = {"kind":"label", "design":digest(design), "case":case}
        record = read_checkpoint(source/f"label-{i:03}.json", expected)["record"]
        check_record(record, case, design)
        if any(r["failures"] or np.shape(r["seconds"]) != (6,3) for r in record["roles"]):
            raise ValueError("This screen needs all six measured thresholds and three complete repeats")
        records.append(record)
    out = new_directory(output)
    save(out/"design.json", DESIGN)
    results = []
    sizes = sorted({c["case"]["config"]["cells"] for c in records})
    for size in sizes:
        fold = new_directory(out/f"excluding-{size}")
        results.extend(fit_fold(records, fold, size))
    methods = list(results[0]["estimated_ratios"])
    ratios = np.array([[r["estimated_ratios"][m] for m in methods] for r in results])
    gains = dict(zip(methods, 1-np.exp(np.log(ratios).mean(axis=0))))
    conventional = ["constant", "rule", "neighbor", "ensemble_ridge"]
    log_ratio = np.log(ratios[:,[methods.index("ensemble_ann")]] / ratios[:,[methods.index(m) for m in conventional]])
    rng = np.random.default_rng(62111)
    # Resample entire mesh groups and then physical cases within each selected size.
    mesh_draw = rng.integers(len(sizes), size=(4000,len(sizes),1))
    per_size = len(results)//len(sizes)
    draws = mesh_draw*per_size + rng.integers(per_size, size=(4000,len(sizes),per_size))
    strongest = 1-np.exp(log_ratio[draws].mean(axis=(1,2))).max(axis=1)
    lower = float(np.quantile(strongest,.05))
    report = {"cases":results,"geometric_projected_reduction_vs_warm":gains,
              "geometric_projected_ensemble_gain_vs_controls":dict(zip(conventional,1-np.exp(log_ratio.mean(axis=0)))),
              "lower_5pct_against_strongest":lower,"gpu_gate":bool(gains["ensemble_ann"] >= .10 and lower > 0)}
    save(out/"summary.json",report)
    print({k:v for k,v in report.items() if k!="cases"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    run(a.source,a.output)
