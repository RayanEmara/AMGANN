"""Compare learned and analytic pressure-correction spaces on held-out meshes."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.pressure_space import Collector, PressureGuess, train_model


METHODS = ("linear", "cubic", "online", "cosine", "pod", "ridge", "ann")


def measure(method, config, rank, model, backend, origin):
    start = perf_counter()
    guess = None if method == "linear" else PressureGuess(method, config, rank, model, origin)
    result, fields, _ = simulate(config, backend, guess.selector if guess else None,
                                 guess_policy=guess, structured=True)
    seconds = perf_counter() - start
    return {"seconds": seconds, "linear": result["linear"],
            "diagnostics": result["diagnostics"]}, {k: fields[k] for k in ("u", "v", "p")}


def compare(runs, fields):
    reference = runs["linear"]["diagnostics"]
    for name, report in runs.items():
        error = {k: float(np.max(np.abs(field - fields["linear"][k]))) for k, field in fields[name].items()}
        if not np.isfinite(list(error.values())).all() or max(error["u"], error["v"]) > 1e-6 or error["p"] > 1e-5:
            raise RuntimeError(f"{name} field mismatch: {error}")
        report["field_differences"] = error
        for d, base in zip(report["diagnostics"], reference, strict=True):
            if not np.isfinite(list(d.values())).all() or d["weak_divergence"] > 1e-8:
                raise RuntimeError(f"{name} projection check failed at step {d['step']}")
            for key in ("pressure_l2_error", "velocity_l2_error", "divergence_l2", "kinetic_energy"):
                if abs(d[key] - base[key]) > 1e-5:
                    raise RuntimeError(f"{name} changed {key} at step {d['step']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["pyamg", "petsc", "petsc-cuda"], default="pyamg")
    parser.add_argument("--train", nargs="+", type=int, default=[20, 32, 48, 64])
    parser.add_argument("--test", nargs="+", type=int, default=[40, 72])
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--dt", type=float, default=.000075)
    parser.add_argument("--origin", choices=["linear", "online"], default="linear",
                        help="Warm pressure predictor corrected by the four spatial methods.")
    args = parser.parse_args()
    if set(args.train) & set(args.test) or args.steps < 4 or args.rounds < 1 or args.rank < 1 or min(args.train) < 3:
        parser.error("Require disjoint meshes, at least 4 steps, positive rounds/rank and train meshes >= 3.")
    out = new_directory(args.output)
    start = perf_counter()
    trajectories = []
    for cells in args.train:
        for dt in (args.dt * .7, args.dt * 1.3):
            cfg = Config(cells=cells, dt=dt, steps=args.steps, warm_start=True)
            collect = Collector(args.origin)
            simulate(cfg, args.backend, guess_policy=collect, structured=True)
            trajectories.append((cfg, collect.examples))
    path = out / "pressure-space.npz"
    train_model(trajectories, path, rank=args.rank)
    write_json(out / "design.json", {"training": [asdict(c) for c, _ in trajectories],
               "test_meshes": args.test, "offline_seconds": perf_counter() - start,
               "backend": args.backend, "rank": args.rank, "structured": True, "theta": 0.5,
               "methods": METHODS, "pressure_correction_origin": args.origin})
    del trajectories
    rng = np.random.default_rng(365)
    for mesh in args.test:
        cfg = Config(cells=mesh, dt=args.dt, steps=args.steps, warm_start=True)
        for name in METHODS:
            measure(name, cfg, args.rank, path, args.backend, args.origin)
        rounds = []
        for index in range(args.rounds):
            if index % len(METHODS) == 0:
                order = rng.permutation(METHODS)
            sequence = np.roll(order, index % len(METHODS)).tolist()
            runs, fields = {}, {}
            for name in sequence:
                runs[name], fields[name] = measure(name, cfg, args.rank, path, args.backend, args.origin)
            compare(runs, fields)
            rounds.append({"order": sequence, "runs": runs})
            write_json(out / f"case-{mesh}.json", {"config": asdict(cfg), "rounds": rounds})
            print(mesh, index + 1, {m: round(runs[m]["seconds"], 4) for m in METHODS}, flush=True)


if __name__ == "__main__":
    main()
