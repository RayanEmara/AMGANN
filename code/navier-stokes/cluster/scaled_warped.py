"""Measure and fit a capacity-scaled warped-mesh threshold selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import os
import json
from contextlib import nullcontext

import numpy as np

from benchmark_warped_gpu import check_record, read_checkpoint, write_checkpoint
from benchmark_warped_thresholds import THRESHOLDS, collect
from ns_amg.fem import Config
from ns_amg.pipeline import versions

DEFAULT_SIZE = "50k"
# Number of training cases, hidden units. The parameter count is 17 * width + 6.
PRESETS = {"5k": (500, 294), "50k": (5000, 2941)}
SEED = 81637
REPEATS = 3
MESHES = {
    "pyamg": {"train": (6, 7, 8, 10, 11, 13, 14, 15, 17, 18),
              "validation": (9, 16), "test": (12, 19)},
    "petsc-cuda": {"train": (24, 30, 36, 42, 48, 56, 64, 72, 80, 88),
                   "validation": (34, 68), "test": (46, 84)},
}


def design(backend, size):
    """The first 500 training cases and both held-out sets match across widths."""
    steps = 3 if backend == "pyamg" else 24
    for split_id, (split, sizes) in enumerate(MESHES[backend].items()):
        rng = np.random.default_rng([SEED, split_id])
        for i in range(PRESETS[size][0] if split == "train" else 100):
            n = sizes[i % len(sizes)]
            k, l = ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1))[rng.integers(5)]
            cfg = Config(cells=n, steps=steps, warm_start=True, x_waves=k, y_waves=l,
                         viscosity=float(np.exp(rng.uniform(np.log(.003), np.log(.65)))),
                         dt=float(rng.uniform(.00125, .005) / n))
            yield {"split": split, "index": i, "backend": backend, "seed": SEED,
                   "thresholds": list(THRESHOLDS), "label_repeats": REPEATS,
                   "case": {"config": asdict(cfg), "strength": float(rng.uniform(.03, .86))}}


def label_path(root, spec):
    return root / spec["split"] / f"label-{spec['index']:05}.json"


def validate(record, spec):
    check_record(record, spec["case"], spec)
    wall = np.asarray(record["baseline_seconds"])
    if wall.shape != (3,) or not np.isfinite(wall).all() or min(wall) <= 0:
        raise ValueError("Invalid simulation baseline")


def measure(task):
    root, spec, environment = task
    path = label_path(root, spec)
    if spec["backend"] == "petsc-cuda" and not path.exists():
        import fcntl
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return measure_once(path, spec, environment)
    measure_once(path, spec, environment)


def measure_once(path, spec, environment):
    header = {**spec, "environment": environment}
    if path.exists():
        validate(read_checkpoint(path, header)["record"], spec)
        return
    rng = np.random.default_rng([SEED, spec["index"], spec["case"]["config"]["cells"]])
    record = collect(spec["case"], rng, backend=spec["backend"], repeats=REPEATS)
    validate(record, spec)
    write_checkpoint(path, {**header, "record": record})


def generate(root, backend, size, workers=1, reverse=False):
    """Two GPUs can scan the same queue from opposite ends, even at unequal speeds."""
    env = versions(backend)
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if backend == "petsc-cuda":
        if workers != 1:
            raise ValueError("Use one process per assigned GPU")
        env.update(image=os.environ["NS_IMAGE_SHA256"], gpu=os.environ["NS_GPU_PROFILE"])
    for split in MESHES[backend]:
        (root / split).mkdir(parents=True, exist_ok=True)
    tasks = [(root, s, env) for s in design(backend, size)]
    if reverse:
        tasks.reverse()
    # Do not fork PETSc. Multiprocessing is for independent CPU cases only.
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        run = pool.map if pool else map
        for i, _ in enumerate(run(measure, tasks), 1):
            if i == 1 or i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} cases checked or collected", flush=True)


def pack(root, backend, size, destination):
    """Check all records before packing timing repeats in case/role/threshold order."""
    specs = list(design(backend, size))
    features, seconds, wall = [], [], []
    environment = None
    for spec in specs:
        packet = read_checkpoint(label_path(root, spec), spec)
        if environment is None:
            environment = packet["environment"]
        if environment != packet["environment"]:
            raise ValueError("Mixed hardware or software profiles")
        record = packet["record"]
        validate(record, spec)
        wall.append(record["baseline_seconds"])
        features.append([row["features"] for row in record["roles"]])
        seconds.append([[t if str(i) not in row["failures"] else [np.nan] * REPEATS
                         for i, t in enumerate(row["seconds"])] for row in record["roles"]])
    with destination.open("xb") as f:
        np.savez_compressed(f, features=np.asarray(features, np.float32), seconds=seconds,
                            baseline_seconds=wall, environment=json.dumps(environment),
                            design=json.dumps(specs, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--backend", choices=MESHES, default="pyamg")
    parser.add_argument("--size", choices=PRESETS, default=DEFAULT_SIZE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reverse", action="store_true", help="Second GPU worker")
    parser.add_argument("--pack", type=Path, help="Verify and pack existing labels instead of collecting")
    args = parser.parse_args()
    if args.pack:
        pack(args.root, args.backend, args.size, args.pack)
    else:
        generate(args.root, args.backend, args.size, args.workers, args.reverse)
