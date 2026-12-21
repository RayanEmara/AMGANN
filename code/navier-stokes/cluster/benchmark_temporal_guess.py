"""Train a small temporal ANN and benchmark actual solves on disjoint mesh sizes."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ns_amg.fem import Config, simulate
from ns_amg.pipeline import new_directory, write_json
from ns_amg.temporal import TemporalGuess, TemporalModel


MODES = ("linear", "quadratic", "cubic", "projected", "ann")


def run(cfg, backend, mode, model_path):
    start = perf_counter()
    model = TemporalModel.load(model_path) if mode == "ann" else None
    policy = TemporalGuess(mode, model) if mode != "linear" else None
    report, fields, _ = simulate(cfg, backend, guess_policy=policy)
    return {"seconds": perf_counter() - start, "linear": report["linear"]}, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["pyamg", "petsc", "petsc-cuda"], default="pyamg")
    parser.add_argument("--train", type=int, nargs="+", default=[12, 20, 32])
    parser.add_argument("--test", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--dt", type=float, default=0.000075)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if set(args.train) & set(args.test) or args.rounds < 1 or args.steps < 4:
        parser.error("Require disjoint meshes, positive rounds and at least four steps.")
    out = new_directory(args.output)
    def config(cells):
        return Config(cells=cells, viscosity=0.05, dt=args.dt, steps=args.steps, warm_start=True)

    start = perf_counter()
    examples = []
    for cells in args.train:
        capture = TemporalGuess("collect")
        simulate(config(cells), args.backend, guess_policy=capture)
        examples.extend(capture.examples)
    model_path = out / "model.npz"
    TemporalModel.fit(examples).save(model_path)
    write_json(out / "design.json", {"train_meshes": args.train, "test_meshes": args.test,
               "backend": args.backend, "training_examples": len(examples),
               "offline_seconds": perf_counter() - start, "modes": MODES, "theta": 0.5})
    rng = np.random.default_rng(3129)
    for cells in args.test:
        cfg = config(cells)
        for mode in MODES:
            run(cfg, args.backend, mode, model_path)
        rounds = []
        for i in range(args.rounds):
            if i % len(MODES) == 0:
                ordering = rng.permutation(MODES)
            order = np.roll(ordering, i % len(MODES)).tolist()
            reports, fields = {}, {}
            for mode in order:
                reports[mode], simulation_fields = run(cfg, args.backend, mode, model_path)
                fields[mode] = {k: simulation_fields[k] for k in ("u", "v", "p")}
            for mode in order:
                errors = {k: float(np.max(np.abs(a - fields["linear"][k]))) for k, a in fields[mode].items()}
                if not np.isfinite(list(errors.values())).all() or max(errors["u"], errors["v"]) > 1e-6 or errors["p"] > 1e-5:
                    raise RuntimeError(f"{mode} field mismatch on mesh {cells}: {errors}")
                reports[mode]["field_differences"] = errors
            rounds.append({"order": order, "runs": reports})
            write_json(out / f"case-{cells}.json", {"config": asdict(cfg), "rounds": rounds})
            print(cells, i + 1, {m: round(reports[m]["seconds"], 3) for m in MODES}, flush=True)


if __name__ == "__main__":
    main()
