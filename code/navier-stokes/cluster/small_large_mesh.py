"""Full warm simulations with the 142-parameter models from job 41198."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from benchmark_hierarchy_followup import validate_fields
from benchmark_warped_anchor import measure
from benchmark_warped_thresholds import ROLES, THRESHOLDS, cases, save
from ns_amg.pipeline import new_directory, versions

ARMS = ("fixed", "constant", "train500", "train5000")
WEIGHTS = {
    "train500": "7f8b44aa3d001f18367a17f1dea397e5453089c3020e8174cfb7325afbb18d7c",
    "train5000": "e74d8c3d70dad37c044ba06f575d7ecb57877cab7a7cb600b4910ed4b6fb502f",
}
SEED = 81355


def orders(index):
    rng = np.random.default_rng([SEED, index])
    perm = rng.permutation(ARMS)
    return [perm[(np.array([0, 1, 3, 2]) + i) % 4].tolist() for i in rng.permutation(4)]


def stage(sources, out, backend):
    hashes = {}
    for arm, source, n in zip(ARMS[2:], sources, (500, 5000)):
        report = json.loads((source / "training.json").read_text())
        if (report["backend"] != backend or report["cases"]["train"] != n
                or report["baseline"]["parameters"] != 142 or report["baseline"]["seed"] != 7):
            raise ValueError("Unexpected baseline or backend")
        weight = source / "baseline.npz"
        hashes[arm] = hashlib.sha256(weight.read_bytes()).hexdigest()
        if backend == "petsc-cuda" and hashes[arm] != WEIGHTS[arm]:
            raise ValueError("Expected the frozen 41198 selector")
        folder = new_directory(out / arm)
        shutil.copyfile(weight, folder / "model.npz")
    pair = report["constant"]["thresholds"]
    if backend == "petsc-cuda" and pair != [.1, .3]:
        raise ValueError("Unexpected constant control")
    save(out / "controls.json", {role: {"constant": THRESHOLDS.index(t)} for role, t in zip(ROLES, pair)})
    return hashes


def paired(case, order, out, backend):
    runs, fields = {}, {}
    for arm in order:
        mode, path = ("ann", out / arm) if arm in WEIGHTS else (arm, out)
        try:
            runs[arm], fields[arm] = measure(mode, case, path, backend)
        except RuntimeError as err:
            if arm == "fixed" or not str(err).startswith("CG failed"):
                raise
            runs[arm] = {"failure": str(err)}
    for arm in fields:
        try:
            validate_fields(runs, {"fixed": fields["fixed"], arm: fields[arm]})
        except RuntimeError as err:
            runs[arm]["failure"] = str(err)
    return {"order": order, "runs": runs}


def summarize(packet):
    rows = packet["rounds"]
    if [r["order"] for r in rows] != orders(packet["index"]):
        raise ValueError("Incomplete or unbalanced case")
    stats = {}
    for arm in ARMS:
        runs = [r["runs"][arm] for r in [packet["warmup"], *rows]]
        if any("failure" in r for r in runs):
            stats[arm] = None
            continue
        if any(r["pair"] != runs[0]["pair"] for r in runs):
            raise ValueError("Frozen threshold changed")
        times = [r["seconds"] for r in runs[1:]]
        if not np.isfinite(times).all() or min(times) <= 0:
            raise ValueError("Invalid wall time")
        stats[arm] = {"pair": runs[0]["pair"], "seconds": times, "median": float(np.median(times))}
    return {"case": packet["case"], "arms": stats}


def compare(rows):
    results = {}
    for name in ARMS[1:]:
        for control in (ARMS[:3] if name == "train5000" else ["fixed"]):
            key = name + "_vs_" + control
            if any(row["arms"][arm] is None for arm in (name, control) for row in rows):
                results[key] = None
                continue
            def values(arm):
                return np.array([row["arms"][arm]["seconds"] for row in rows])
            a, b = values(name), values(control)
            ratios = np.median(a, axis=1) / np.median(b, axis=1)
            results[key] = {"gain": float(1 - np.exp(np.log(ratios).mean())),
                            "case_wins": int((ratios < 1).sum()), "round_wins": int((a < b).sum()),
                            "same_choices": sum(r["arms"][name]["pair"] == r["arms"][control]["pair"]
                                                for r in rows)}
    return results


def run(sources, destination, smoke=False):
    backend = "pyamg" if smoke else "petsc-cuda"
    out = new_directory(destination)
    hashes = stage(sources, out, backend)
    meshes = (6,) if smoke else (104, 200, 320)
    targets = cases(meshes, (.28,) if smoke else (.28, .66), (.035,) if smoke else (.035, .23))
    if smoke:
        targets[0]["config"]["steps"] = 2
    np.random.default_rng(SEED).shuffle(targets)
    save(out / "design.json", {"backend": backend, "versions": versions(backend), "cases": targets,
          "allocation": os.environ.get("NS_ALLOCATION"), "image": os.environ.get("NS_IMAGE_SHA256"),
          "seed": SEED, "sha256": hashes, "arms": ARMS, "rounds": 4,
          "metric": "One warm-up then four balanced rounds. Equal-case geometric mean of median full wall time ratios."})
    summary = []
    for i, case in enumerate(targets):
        print("case", i + 1, "/", len(targets), "cells", case["config"]["cells"], flush=True)
        packet = {"index": i, "case": case, "warmup": paired(case, ARMS, out, backend), "rounds": []}
        for order in orders(i):
            packet["rounds"].append(paired(case, order, out, backend))
            save(out / f"case-{i:02}.json", packet)
            print("round", len(packet["rounds"]), flush=True)
        summary.append(summarize(packet))
    results = {"all": compare(summary), "cases": summary, "by_size": {
        str(n): compare([s for s in summary if s["case"]["config"]["cells"] == n]) for n in meshes}}
    save(out / "summary.json", results)
    print(results["all"])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("small", type=Path, help="500-case fit directory")
    p.add_argument("large", type=Path, help="5000-case fit directory")
    p.add_argument("output", type=Path)
    p.add_argument("--cpu-smoke", action="store_true")
    args = p.parse_args()
    run((args.small, args.large), args.output, args.cpu_smoke)
