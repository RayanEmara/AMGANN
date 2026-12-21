"""Fit a five-output AMG cost model and time it on held-out Navier–Stokes meshes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_selector import VelocitySelector, features, train
from benchmark_warm_policy import replay
from ns_amg.fem import Config, simulate
from ns_amg.linear import SolverChoice
from ns_amg.pipeline import CANDIDATES, new_directory, write_json


PRESSURE_MESHES = (24, 40, 64, 128, 192, 224, 320)
TEST_MESHES = (72, 144, 288)
BASE = CANDIDATES.index(0.5)


def case(cells):
    return Config(cells=cells, viscosity=0.05, dt=0.000075, steps=24, warm_start=True)


def velocity_records(sources, original_design):
    actions = json.loads(original_design.read_text())["actions"]
    columns = [actions.index(asdict(SolverChoice(theta=t))) for t in CANDIDATES]
    records = []
    for source in sources:
        for row in json.loads(source.read_text()):
            cfg = Config(**row["config"])
            if cfg.cells in TEST_MESHES or not cfg.warm_start or cfg.steps != 24:
                raise ValueError(f"Incompatible training case: {cfg}")
            costs = np.median(np.asarray(row["seconds"])[columns], axis=1)
            records.append({"role": "velocity", "config": asdict(cfg), "split": "train",
                            "features": [*row["features"], 0.0], "cost_ratio": (costs / costs[BASE]).tolist()})
    return records


def pressure_record(cfg, rng):
    _, _, (matrices, sequences) = simulate(cfg, "petsc-cuda", capture=True)
    matrix = matrices["pressure"]
    times = [[] for _ in CANDIDATES]
    for rep in range(4):
        for i in rng.permutation(len(CANDIDATES)):
            seconds = replay(matrix, sequences["pressure"], SolverChoice(theta=CANDIDATES[i]),
                             cfg.rtol, components=1)
            if rep:
                times[i].append(seconds)
    costs = np.median(times, axis=1)
    return {"role": "pressure", "config": asdict(cfg), "split": "train",
            "features": [*features(matrix).tolist(), 1.0], "seconds": times,
            "cost_ratio": (costs / costs[BASE]).tolist()}


class ThresholdSelector(VelocitySelector):
    def __call__(self, matrix, role, horizon):
        x = np.append(features(matrix), np.float32(role == "pressure"))
        scores = self.scores(x)
        if scores.shape != (len(CANDIDATES),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite cost prediction per AMG threshold")
        return CANDIDATES[int(np.argmin(scores))]


def benchmark(cfg, model, out, rng):
    def run(mode):
        start = perf_counter()
        selector = ThresholdSelector(model) if mode == "ann" else None
        report, fields, _ = simulate(cfg, "petsc-cuda", selector)
        seconds = perf_counter() - start
        for op in report["linear"].values():
            assert op["preconditioner"] == "hypre" and op["theta"] in CANDIDATES
        return {"seconds": seconds, "linear": report["linear"],
                "selection_seconds": report["selection_seconds"]}, fields

    for mode in ("fixed", "ann"):
        run(mode)
    rounds = []
    # Each two-round block puts each method first once.
    for _ in range(3):
        order = rng.permutation(["fixed", "ann"]).tolist()
        for sequence in (order, order[::-1]):
            results, fields = {}, {}
            for mode in sequence:
                results[mode], fields[mode] = run(mode)
            errors = {k: float(np.max(np.abs(fields["ann"][k] - fields["fixed"][k]))) for k in ("u", "v", "p")}
            if not np.isfinite(list(errors.values())).all() or max(errors["u"], errors["v"]) > 1e-6 or errors["p"] > 1e-5:
                raise RuntimeError(f"Field check failed: {errors}")
            rounds.append({"order": sequence, "runs": results, "field_differences": errors})
            write_json(out / f"case-{cfg.cells}.json", {"config": asdict(cfg), "rounds": rounds})
            print("round", cfg.cells, len(rounds), {k: round(r["seconds"], 3) for k, r in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = new_directory(args.output)
    rng = np.random.default_rng(530)
    start = perf_counter()
    records = velocity_records([args.original / "labels.json", args.large / "labels.json"], args.original / "design.json")
    for mesh in PRESSURE_MESHES:
        records.append(pressure_record(case(mesh), rng))
        write_json(out / "labels.json", records)
        print("pressure labels", mesh, flush=True)
    train_meshes = sorted({r["config"]["cells"] for r in records})
    if set(train_meshes).intersection(TEST_MESHES):
        raise ValueError("Training and evaluation meshes overlap")
    model = train(records, out, "amg-thresholds.npz")
    write_json(out / "design.json", {"candidates": CANDIDATES, "train_meshes": train_meshes, "test_meshes": TEST_MESHES,
               "training_groups": len(records), "new_offline_seconds": perf_counter() - start,
               "baseline": "AMG 0.5 for velocity and pressure, warm CG starts"})
    for mesh in TEST_MESHES:
        benchmark(case(mesh), model, out, rng)
